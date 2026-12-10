from flatland.envs.rail_env import RailEnv
from flatland.envs.rail_env_policies import RailEnvPolicy
from flatland.envs.rail_env_action import RailEnvActions
from flatland.envs.step_utils.states import TrainState
from flatland.envs.agent_utils import EnvAgent
import copy
import numpy as np

def step(env: RailEnv, policy: RailEnvPolicy, obs, override=None):
    """Takes a single step in the env according to a policy. Override allows us to intervene
    and override for counterfactual analysis and force an agent to stop. 
    env: RailEnv from Flatland 
    policy: RailEnvPolicy (policy output of make_policy in policies.py)
    obs: environment observation
    override: dictionary of agent handles to actions being overridden 
    Returns:
        obs: observations return by env.step function
        done: True if all agents have reached destination; False if >= 1 hasn't
    """
    handles = env.get_agent_handles() # agent handles
    actions = policy.act_many(handles, [obs[handle] for handle in handles]) # actions specified by policy
    if override: actions.update(override) # override for actions in override 
    obs, _, dones, _ = env.step(actions) # step the environment 
    return obs, dones["__all__"]

def run_until(env: RailEnv, policy: RailEnvPolicy, obs, t):
    """
    run_until steps environment according to a given policy starting from some observation until a given
    intervention time t.
    env: RailEnv from Flatland 
    policy: RailEnvPolicy (policy output of make_policy in policies.py)
    obs: start state 
    t: intervention time timestep (int)
    Returns:
        obs: observation at time t
        done: True if all agents have reached destination; False if >= 1 hasn't
    """
    done = env.dones["__all__"]
    # step until either intervention time reached or all trains have reach their destination
    while not done and env._elapsed_steps < t:
        obs, done = step(env, policy, obs)
    return obs, done 

def fork(env: RailEnv, policy, obs):
    # create to a copy of the environment to intervene and hold a train for some number of timesteps
    return copy.deepcopy((env, policy, obs))

def on_time(agent: EnvAgent):
    # helper that computes whether an agent reach their destination on time 
    return agent.arrival_time is not None and agent.arrival_time <= agent.latest_arrival
        

def rollout(env: RailEnv, policy, obs, hold=None):
    """rollout rolls out a policy from a given observation and hold trains in hold (counterfactual analysis)
    policy: policy output from make_policy
    obs: obs from Flatland env 
    hold: dictionary from train handles to int giving number of timesteps to hold them for; if None no trains held
    Returns: dict mapping agent handles to a dict containing arrival time and whether they are on time
    """
    hold_remaining = hold.copy() if hold else {} # increments holds down each timestep
    done = env.dones["__all__"]
    override = None # dict of train handles to override
    while not done: # episode has not terminated
        if hold_remaining: # still trains which haven't been held for designated amount of time
            # override for step
            override = {agent: RailEnvActions.STOP_MOVING for agent, rmn in hold_remaining.items() if rmn > 0}
            # each value of hold_remaining decremented by 1 since train been held for 1 timestep
            nxt = {}
            for agent, rmn in hold_remaining.items():
                if rmn > 1: # train still has to wait before released from intervention
                    nxt[agent] = rmn - 1
            hold_remaining = nxt
                    
        else: 
            override = None 
        # step environment with helper
        obs, done = step(env, policy, obs, override)
    # results dictionary; each handle maps to a dict keyed "arrival_time" and "on_time" indicator 
    res = {agent.handle: {"arrival_time": agent.arrival_time, "on_time": on_time(agent)} for agent in env.agents}
    return res

def perturb(env: RailEnv, rng: np.random.Generator, n):
    """Use random number generator to choose n trains without replacement to hold. This forks n new envionments
    where only that train is held in each environment. We only perturb moving and ready to depart trains.
    env: RailEnv from Flatland environment
    rng: random number generator for perturbation selection
    n: number of trains to hold 
    This function forks n new copies of the environment for each random perturbation selected by rng
    Returns: List of agents to hold by handles 
    """
    # filter to only moving trains
    moving = [agent.handle for agent in env.agents if agent.state == TrainState.MOVING or agent.state == TrainState.READY_TO_DEPART]
    sample = min(n, len(moving)) # sample as many trains as possible 
    to_stop = rng.choice(moving, size=sample, replace=False)  # choose the handles of trains to stop
    res = [int(i) for i in to_stop]
    return res
        

