from flatland.envs.rail_env import RailEnv
from flatland.envs.rail_env_policies import RailEnvPolicy
from flatland.envs.rail_env_action import RailEnvActions
from flatland.envs.step_utils.states import TrainState
from flatland.envs.agent_utils import EnvAgent
import copy
import numpy as np

def step(env: RailEnv, policy: RailEnvPolicy, obs, override=None):
    "Takes a single step in the env. override is a dictionary specifying which trains actions to override."
    handles = env.get_agent_handles()
    actions = policy.act_many(handles, [obs[handle] for handle in handles])
    if override: actions.update(override)
    obs, _, dones, _ = env.step(actions)
    return obs, dones["__all__"]

def run_until(env: RailEnv, policy: RailEnvPolicy, obs, t):
    done = env.dones["__all__"]
    while not done and env._elapsed_steps < t:
        obs, done = step(env, policy, obs)
    return obs, done 

def fork(env: RailEnv, policy, obs):
    return copy.deepcopy((env, policy, obs))

def on_time(agent: EnvAgent):
    return agent.arrival_time is not None and agent.arrival_time <= agent.latest_arrival
        

def rollout(env: RailEnv, policy, obs, hold=None):
    """Rolls out the policy with pertubations specified in hold dictionary mapping pids to how many
    timesteps to hold those trains for. This implements are the holds and completes the policy rollout."""
    hold_remaining = hold.copy() if hold else {}
    done = env.dones["__all__"]
    override = None 
    while not done:
        if hold_remaining:
            override = {agent: RailEnvActions.STOP_MOVING for agent, rmn in hold_remaining.items() if rmn > 0}
            nxt = {}
            for agent, rmn in hold_remaining.items():
                if rmn > 1:
                    nxt[agent] = rmn - 1
            hold_remaining = nxt
                    
        else: 
            override = None 
        obs, done = step(env, policy, obs, override)
    res = {agent.handle: {"arrival_time": agent.arrival_time, "on_time": on_time(agent)} for agent in env.agents}
    return res

def perturb(env: RailEnv, rng: np.random.Generator, n):
    """Use random number generator to choose n trains without replacement to hold. We only perturb
    moving trains."""
    moving = [agent.handle for agent in env.agents if agent.state == TrainState.MOVING or agent.state == TrainState.READY_TO_DEPART]
    sample = min(n, len(moving))
    to_stop = rng.choice(moving, size=sample, replace=False)
    res = [int(i) for i in to_stop]
    return res
        

