import modal
from dataclasses import replace

app = modal.App("flatland-rl")
volume = modal.Volume.from_name("flatland-data")
VOL = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install_from_requirements("requirements.txt")
    .add_local_python_source("src")
    .add_local_dir("configs", remote_path="/root/configs")
)

# training layout, we only train on the simplest layout and still struggle to converge
LAYOUTS = ["30x30_5"]
SEEDS = [0, 1, 2] # seeds 0, 1, 2 to seed PPO policies 


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=16384,
              timeout=12 * 3600, nonpreemptible=True) # nonpreemtible to avoide interruptions (3x cost)
def train_rl_run(cfg):
    from src.rl.ppo import train_rl, rl_run_name
    print("RUN", rl_run_name(cfg))
    # return train_rl; we run on the cpu since Flatland env is cpu bound
    return train_rl(cfg, commit_fn=volume.commit, device="cpu")


def make_runs(time_limit_h):
    from src.rl.rl_cfg import RLCfg
    # base config, change this to change parameters on modal runs 
    base = replace(RLCfg(), config_dir="/root/configs", out_root=f"{VOL}/rl_results",
                   gamma=0.999, ent_coef=0.01, num_eval=10, eval_every=20,
                   max_steps=3000000, time_limit_h=time_limit_h,
                   extra="np")
    return [replace(base, layout=layout, seed=s) for layout in LAYOUTS for s in SEEDS]


@app.local_entrypoint()
def main(test: bool = False, dry_run: bool = False):
    from src.rl.ppo import rl_run_name
    runs = make_runs(time_limit_h=0.15 if test else 10.0) # 10 hour limit
    if test:
        runs = runs[:1] # testing run (short)
    for c in runs:
        print(rl_run_name(c))
    if dry_run:
        return
    if test:
        print(train_rl_run.remote(runs[0])) # blocks; logs stream here
        return
    for c in runs:
        train_rl_run.spawn(c)
    print(f"spawned {len(runs)} runs")