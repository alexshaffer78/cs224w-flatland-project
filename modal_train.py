import modal
from dataclasses import replace

app = modal.App("flatland-train")
volume = modal.Volume.from_name("flatland-data")
VOL = "/data" # must match the mount path in modal_app.py

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install_from_requirements("requirements.txt")
    .add_local_python_source("src")
)

# convs to train
CONVS = ["gin", "rgcn_mean", "rgcn_max", "mlp"]
# we run many of our experiments on 40x40_20 since most complex
OTHER_LAYOUTS = ["30x30_5", "30x30_10", "40x40_10"]
ALL_LAYOUTS = ["30x30_5", "30x30_10", "40x40_10", "40x40_20"]
NUM_WORKERS = 3 


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=32768, timeout=2 * 3600)
def build_dataset(cfg):
    # builds PyG dataset
    from src.train.gnn_train import build_datasets
    tr, va, te = build_datasets(cfg) # runs process() if not already collated
    volume.commit()
    return f"{cfg.layout}/{cfg.formulation}/{cfg.mode}/pe{cfg.pe_k}: {len(tr)}/{len(va)}/{len(te)}"

def _train(cfg):
    # train wrapper function specifies commit_fn necessary for modal
    from src.train.gnn_train import train, run_name
    print("RUN", run_name(cfg))
    volume.reload() # see datasets committed by build_dataset
    return train(cfg, commit_fn=volume.commit)


@app.function(image=image, volumes={VOL: volume}, gpu="L4", cpu=4, memory=16384, timeout=3 * 3600)
def train_factual(cfg):
    # smaller dataset requires less memory 
    return _train(cfg)


@app.function(image=image, volumes={VOL: volume}, gpu="L4", cpu=4, memory=32768, timeout=6 * 3600)
def train_cf(cfg):
    return _train(cfg)


def cf_runs(base, formulations):
    # counter factual (experiment 3 runs), specify model features you want here
    runs = []
    for form in formulations:
        for conv in CONVS:
            for pe_k in [0, 16]:
                # changed run features you want 
                runs.append(replace(base, mode="counterfactual", formulation=form, conv=conv,
                                    targets=("arrived", "delay"), pos_weight_target="arrived",
                                    pe_k=pe_k, pe_sign="flip", max_epochs=15,
                                    extra=f"pe{pe_k}"))
    return runs


def factual_runs(base, formulations):
    # counter factual (experiment 3 runs), specify model features you want here
    runs = []
    for form in formulations:
        for conv in CONVS:
            # change to run features you want 
            for pe_k, sign in [(0, "flip"), (8, "flip"), (8, "abs"), (16, "flip"), (16, "abs")]:
                runs.append(replace(base, mode="factual", formulation=form, conv=conv,
                                    targets=("on_time", "time"), pos_weight_target="on_time",
                                    pe_k=pe_k, pe_sign=sign, extra=f"pe{pe_k}-{sign}"))
    return runs


def layout_runs(base, formulations, layouts):
    # core grid on other layouts: convs x formulations x {cf, factual}, PE 16 + flip only
    cf, fa = [], []
    # add layout you want to run across
    for layout in layouts:
        lb = replace(base, layout=layout)
        cf += [c for c in cf_runs(lb, formulations) if c.pe_k == 16]
        fa += [c for c in factual_runs(lb, formulations) if c.pe_k == 16 and c.pe_sign == "flip"]
    return cf + fa


def make_grid(stage):
    from src.train.run_cfg import RunCfg
    from src.data.decode import FORMULATIONS
    base = RunCfg(num_workers=NUM_WORKERS) # 40x40_20, dla, modal paths

    # various runs
    if stage == "timing": # one counterfactual epoch (the slowest case) for timing
        return [replace(cf_runs(base, FORMULATIONS[:1])[1], max_epochs=1, extra="timing")]
    if stage == "cf": # just run counter factual experiments
        return cf_runs(base, FORMULATIONS)
    if stage == "factual": # just run factual experiments 
        return factual_runs(base, FORMULATIONS)
    if stage == "full": # counterfactual first: the longest runs start first
        return cf_runs(base, FORMULATIONS) + factual_runs(base, FORMULATIONS)
    if stage == "layouts": # run for other other layouts
        return layout_runs(base, FORMULATIONS, OTHER_LAYOUTS)
    if stage == "final": # finall runs on all, main training run
        runs = []
        for layout in ALL_LAYOUTS:
            for conv in ["gin", "rgcn_mean"]:
                for target in ["arrived", "delay"]:
                    runs.append(replace(base, layout=layout, mode="counterfactual",
                                        formulation="condensed_undirected", conv=conv,
                                        targets=(target,), pos_weight_target="arrived",
                                        pe_k=16, pe_sign="flip", max_epochs=20,
                                        stop_early_worse=20, extra=f"{target}-pe16"))
        return runs
    raise ValueError(f"unknown stage {stage}")


@app.local_entrypoint()
def main(stage: str = "timing", dry_run: bool = False):
    from src.train.gnn_train import run_name
    runs = make_grid(stage)

    # unique datasets needed by this grid
    seen, to_build = set(), []
    for c in runs:
        key = (c.layout, c.policy, c.formulation, c.mode, c.pe_k)
        if key not in seen:
            seen.add(key)
            to_build.append(c)
    print(f"{len(runs)} runs, {len(to_build)} datasets")

    if dry_run:
        for c in runs:
            print(run_name(c))
        return

    # build each dataset once
    for r in build_dataset.map(to_build, return_exceptions=True):
        print("built", r)

    # timing - block on the run so logs stream here
    if stage == "timing":
        print(train_cf.remote(runs[0]))
        return

    # everything else: spawn; needs `modal run --detach` or the runs are cancelled on exit
    for c in runs:
        fn = train_cf if c.mode == "counterfactual" else train_factual
        fn.spawn(c)
    print(f"spawned {len(runs)} runs")