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
import pickle
import argparse
import yaml

def intervention_times(max_steps, config: Config, rng: np.random.Generator):
    """
    Selects time in environment to intervene for each agent being intervened on.
    max_steps: max number of steps environment takes before episode terminated
    config: data/config.py Config
    rng: random number generator to generate times to select intervention
    Returns: sorted (ascending order) list of intervention times 
    """
    low = int(config.perturb_start * max_steps) # time t from which interventions can be selected
    high = int(config.perturb_end * max_steps) # time t after which interventions cannot be selected
    sample = min(high-low, config.interventions) # make sure not more interventions than timesteps
    times = rng.choice(np.arange(low, high), size=sample, replace=False) # select intervention times
    res = sorted([int(time) for time in times]) # sorted list of times to intervene
    return res

def get_snapshot(env: RailEnv):
    """Saves a snapshot of current environment and what happens by end after given intervention made"""
    return {
        "t": env._elapsed_steps, # time in environment
        "agents": get_agents(env.agents), # agents in dict form; extracted from env as dict using get_agents
        "moving": [agent.handle for agent in env.agents if agent.state == TrainState.MOVING], # track moving agents
        "perturbed": [] # list of results, updated once episode terminates 
    }


def generate(seed, policy_name, config: Config, intervention_seed, perturb_seed, post_seed=None):
    """Generates all data out puts for env generated from seed according to specifications in config. First
    index in snapshots holds the baseline with no intervention.
    seed: int random seed to generate random rail network given config
    policy_name: "shortest_path" or "deadlock_avoidance_heuristic"
    config: data/config.py Config dataclass with environment specs
    intervention_seed: seed for intervention time rng
    perturb_seed: seed for data/rollout.py perturb()
    post_seed: seed to reset environment stochastics while maintaing same rail structure
    Returns: a dict summarizing result of all interventions; all info to construct PyG graphs and env
    """
    policy, obs_builder = make_policy(policy_name, seed) # convert policy name into policy and obsbuilder objects
    out = make_env(seed, config, post_seed, obs_builder) # make the environment
    if not out: # make sure env gets made
        return None
    env, obs = out # env and start obs
    rng_intervention = np.random.default_rng(intervention_seed)
    rng_perturb = np.random.default_rng(perturb_seed)
    # find intervention times 
    interventions = intervention_times(env._max_episode_steps, config, rng_intervention)

    # snapshot of environment before any intervention
    snapshots = [get_snapshot(env)]
    # iterate through each intervention time
    for t in interventions:
        # run the baseline environment (no interventions) until the next intervention time
        obs, done = run_until(env, policy, obs, t)
        if done: break # all trains arrived
        snapshot = get_snapshot(env) # get a snapshot of the environment before anything happens
        handles = perturb(env, rng_perturb, config.perturb_num_trains) # agent handles to pertub
        # for each of the pertubation times specified in the config hold each train handles for that amount of time
        for perturb_time in config.hold_times:
            for handle in handles:
                # maps handle to hold_time; allows for future research in which many trains held in same env
                hold = {handle: perturb_time}
                # create a copy of the environment and rollout to end, hold train handle for perturb_time steps
                res = rollout(*fork(env, policy, obs), hold) # res is dict output from rollout.py rollout()
                snapshot["perturbed"].append({"hold": hold, "res": res}) # append to perturbed list which track what happened in env 
        snapshots.append(snapshot) # save the snapshot

    snapshots[0]["perturbed"].append({"hold": {}, "res": rollout(env, policy, obs)}) # the first snapshot holds baseline
    return{
        "seed": seed, # for replicability
        "policy": policy_name,
        "config": asdict(config), # convert config from data class to dict 
        "intervention_seed": intervention_seed, # for replicability
        "perturb_seed": perturb_seed, # for replicability
        "post_seed": post_seed, # for replicability
        "max_steps": env._max_episode_steps, # for various normalization steps
        "grid": env.rail.grid, # just a numpy array
        "dist": env.distance_map.get().astype(np.float32),
        "snapshots": snapshots # all snapshots
    }

### data generation mechanics and helpers, mainly file saving, etc. ###

def get_path(out_dir, policy_name, seed):
    """
    out_dir: string specify where to save results
    policy_name: "shortest_path" or "deadlock_avoidance_heuristic"
    seed: seed used to generate layout
    returns: Path to output directory for results
    """
    path = os.path.join(out_dir, policy_name, f"layout_{seed:05d}.pkl")
    return path 


def save_result(result, out_dir):
    """
    result: output of one call to generate (dict)
    out_dir: string specifying directory where to save results
    """

    policy_name, seed = result["policy"], result["seed"]
    path = get_path(out_dir, policy_name, seed) # path to save results at
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    # pickle results 
    tmp = path + ".tmp" # store to tmp file
    with open(tmp, "wb") as f:
        pickle.dump(result, f, pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path) # store to specified path

def load_result(path):
    """
    path: path to output of save_result; loads
    Returns: dict (see generate() return)
    """
    with open(path, "rb") as f:
        return pickle.load(f)
    
def generate_save(seed, policy_name, config, out_dir, post_seed=None):
    """
    calls generate on a seed and saves the pickled result
    seed: seed use to generate layout
    policy_name: "shortest_path" or "deadlock_avoidance_heuristic"
    config: data/config.py Config() dataclass
    out_dir: directory to save all results at
    post_seed: optional, for env reset (keeps layout)
    Returns: dict confirming save properly 
    """
    path = get_path(out_dir, policy_name, seed)
    if os.path.exists(path): # don't regenerate if already there
        return {"seed": seed, "status": "already_exists"}
    # offset intervention seed and perturb seed
    intevention_seed = 100000 + seed 
    perturb_seed = 200000 + seed 
    # generate results dict for a given seed
    res = generate(seed, policy_name, config, intevention_seed, perturb_seed, post_seed)
    if res is None:
        # not able to generate result for seed (env failed to generate rail layout for that seed)
        return {"seed": seed, "status": "skipped"}
    save_result(res, out_dir)
    return {"seed": seed, "status": "saved"} # all good

def generate_batch(seeds, policy_name, config_dict, out_dir):
    """
    seeds: range of seeds to generate results for (2-tuple of ints)
    policy_name: "shortest_path" or "deadlock_avoidance_heuristic"
    config_dict: config in dict form (refer to Config())
    out_dir: directory to save all results at
    Returns: List of dicts keyed "seed" and "status" to confirm all runs went according to plan
    """
    config = Config(**config_dict)
    output_status = []
    # generate and save results for entire batch
    for seed in seeds:
        status = generate_save(seed, policy_name, config, out_dir, post_seed=None)
        output_status.append(status)
    return output_status 

def load_config(path):
    """Loads config stored as .yaml at path name"""
    with open(path) as f:
        return asdict(Config(**yaml.safe_load(f)))
    
if __name__ == "__main__":
    # run data generation script locally (we recommend using Modal!)
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True) # specify policy name 
    p.add_argument("--seeds", type=int, nargs=2, required=True) # specify seeds range
    p.add_argument("--config", required=True) # str(path) to .yaml file containing config
    p.add_argument("--out", default="data/raw") # str(out_path) to .yaml (root/data/raw for compatability)
    args = p.parse_args()

    summaries = generate_batch(range(args.seeds[0], args.seeds[1]), args.policy, load_config(args.config), args.out)
    for s in summaries:
        print(s)
    

    

    



    






    