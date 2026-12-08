from .config import Config
import numpy as np 
from .policies import make_policy
from .envs import make_env
from .rollout import run_until, rollout, fork, perturb
from .utils import get_agents

from flatland.envs.rail_env import RailEnv
from flatland.envs.step_utils.states import TrainState

from dataclasses import asdict

import os
import time
import pickle
import argparse
import yaml

def intervention_times(max_steps, config: Config, rng: np.random.Generator):
    low = int(config.perturb_start * max_steps)
    high = int(config.perturb_end * max_steps)
    sample = min(high-low, config.interventions)
    times = rng.choice(np.arange(low, high), size=sample, replace=False)
    res = sorted([int(time) for time in times])
    return res

def get_snapshot(env: RailEnv):
    return {
        "t": env._elapsed_steps,
        "agents": get_agents(env.agents),
        "moving": [agent.handle for agent in env.agents if agent.state == TrainState.MOVING],
        "perturbed": []
    }


def generate(seed, policy_name, config: Config, intervention_seed, perturb_seed, post_seed=None):
    """Generates all data out puts for env generated from seed according to specifications in config. First
    index in snapshots holds the baseline with no intervention."""
    policy, obs_builder = make_policy(policy_name, seed)
    out = make_env(seed, config, post_seed, obs_builder)
    if not out: # make sure env gets made
        return None
    env, obs = out 
    rng_intervention = np.random.default_rng(intervention_seed)
    rng_perturb = np.random.default_rng(perturb_seed)
    interventions = intervention_times(env._max_episode_steps, config, rng_intervention)

    snapshots = [get_snapshot(env)]
    for t in interventions:
        obs, done = run_until(env, policy, obs, t)
        if done: break
        snapshot = get_snapshot(env)
        handles = perturb(env, rng_perturb, config.perturb_num_trains)
        for perturb_time in config.hold_times:
            for handle in handles:
                hold = {handle: perturb_time}
                res = rollout(*fork(env, policy, obs), hold)
                snapshot["perturbed"].append({"hold": hold, "res": res})
        snapshots.append(snapshot)

    snapshots[0]["perturbed"].append({"hold": {}, "res": rollout(env, policy, obs)})
    return{
        "seed": seed,
        "policy": policy_name,
        "config": asdict(config),
        "intervention_seed": intervention_seed,
        "perturb_seed": perturb_seed,
        "post_seed": post_seed,
        "max_steps": env._max_episode_steps,
        "grid": env.rail.grid,
        "dist": env.distance_map.get().astype(np.float32),
        "snapshots": snapshots
    }

def get_path(out_dir, policy_name, seed):
    path = os.path.join(out_dir, policy_name, f"layout_{seed:05d}.pkl")
    return path 


def save_result(result, out_dir):
    policy_name, seed = result["policy"], result["seed"]
    path = get_path(out_dir, policy_name, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(result, f, pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)

def load_result(path):
    with open(path, "rb") as f:
        return pickle.load(f)
    
def generate_save(seed, policy_name, config, out_dir, post_seed=None):
    path = get_path(out_dir, policy_name, seed)
    if os.path.exists(path):
        return {"seed": seed, "status": "already_exists"}
    intevention_seed = 100000 + seed 
    perturb_seed = 200000 + seed 
    res = generate(seed, policy_name, config, intevention_seed, perturb_seed, post_seed)
    if res is None:
        return {"seed": seed, "status": "skipped"}
    save_result(res, out_dir)
    return {"seed": seed, "status": "saved"}

def generate_batch(seeds, policy_name, config_dict, out_dir):
    config = Config(**config_dict)
    output_status = []
    for seed in seeds:
        status = generate_save(seed, policy_name, config, out_dir, post_seed=None)
        output_status.append(status)
    return output_status 

def load_config(path):
    with open(path) as f:
        return asdict(Config(**yaml.safe_load(f)))
    
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True)
    p.add_argument("--seeds", type=int, nargs=2, required=True)
    p.add_argument("--config", required=True) 
    p.add_argument("--out", default="data/raw")
    args = p.parse_args()

    summaries = generate_batch(range(args.seeds[0], args.seeds[1]), args.policy, load_config(args.config), args.out)
    for s in summaries:
        print(s)
    

    

    



    






    