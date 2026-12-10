import modal

app = modal.App("flatland-data")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install_from_requirements("requirements.txt")
    .add_local_python_source("src")
)

volume = modal.Volume.from_name("flatland-data", create_if_missing=True)
DATA = "/data"

# if you add more configs in config/ add them here
CONFIGS = ["30x30_5", "30x30_10", "40x40_10", "40x40_20"]
POLICIES = ["shortest_path", "deadlock_avoidance_heuristic"]


@app.function(image=image, volumes={DATA: volume}, cpu=1.0, memory=4096, timeout=2*60*60)
def run_chunk(cfg_name: str, policy: str, seeds: list[int], config_dict: dict, near_cnt: int):
    # runs chunk of seeds generating data and processing it into PyG graphs
    from src.data.data_generator import generate_batch
    from src.data.decode import proccess_batch, FORMULATIONS

    raw_dir = f"{DATA}/raw/{cfg_name}"
    out_dir = f"{DATA}/processed/{cfg_name}"
    # generate a batch of data with data_generator and process with process_batch 
    gen_statuses = generate_batch(seeds, policy, config_dict, raw_dir)
    proc_statuses = proccess_batch(seeds, policy, FORMULATIONS, raw_dir, out_dir, near_cnt)
    volume.commit()
    return gen_statuses, proc_statuses


@app.local_entrypoint()
def main(configs: str = ",".join(CONFIGS), policies: str = ",".join(POLICIES),
         start: int = 0, end: int = 1500, chunk: int = 25, near_cnt: int = 3):
    from src.data.data_generator import load_config

    jobs = [] # list of tuples with args to run run_chunk on
    # for each cfg_name e.g. 30x30_5 load configs/{cfg_name.yaml}
    for cfg_name in configs.split(","):
        config_dict = load_config(f"configs/{cfg_name}.yaml")
        for policy in policies.split(","):
            for s in range(start, end, chunk): # chunk up seeds into groups of 25
                seeds = list(range(s, min(s + chunk, end)))
                jobs.append((cfg_name, policy, seeds, config_dict, near_cnt))

    print(f"launching {len(jobs)} chunks")
    failed = []
    # run_check.starmap runs each job in parallel and job, res are input tuble and output respectively
    for job, res in zip(jobs, run_chunk.starmap(jobs, return_exceptions=True)):
        cfg_name, policy, seeds = job[0], job[1], job[2] # generate_batch 
        tag = f"{cfg_name:9s} {policy[:4]} seeds {seeds[0]:5d}-{seeds[-1]:5d}"
        if isinstance(res, Exception):
            failed.append(tag)
            print("failed", tag, repr(res))
        else:
            gen_statuses, proc_statuses = res
            print(tag, "gen:", gen_statuses, "proc:", proc_statuses)

    print(f"\ndone: {len(jobs) - len(failed)}/{len(jobs)} chunks ok")
    for tag in failed:
        print("failed:", tag)