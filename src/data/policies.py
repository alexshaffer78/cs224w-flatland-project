from flatland.envs.observations import FullEnvObservation
from flatland.envs.rail_env_policies import ShortestPathPolicy
from flatland_baselines.deadlock_avoidance_heuristic.policy.deadlock_avoidance_policy import DeadlockAvoidanceHeuristics

def make_policy(policy_name, seed: int):
    if policy_name == "shortest_path":
        policy = ShortestPathPolicy()
        obs_builder = FullEnvObservation()
    elif policy_name == "deadlock_avoidance_heuristic":
        policy = DeadlockAvoidanceHeuristics(seed=seed)
        obs_builder = FullEnvObservation()
    else:
        raise ValueError(f"No policy named {policy_name}")
    return policy, obs_builder



    