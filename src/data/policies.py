from flatland.envs.observations import FullEnvObservation
from flatland.envs.rail_env_policies import ShortestPathPolicy
from flatland_baselines.deadlock_avoidance_heuristic.policy.deadlock_avoidance_policy import DeadlockAvoidanceHeuristics

def make_policy(policy_name, seed: int):
    """
    Initializes the two policies we test in our factual and counterfactual prediction tasks. 
    policy_name: one of two environment provided baselines "shortest_path" and "deadlock_avoidance_heuristic"
    seed: seed for DeadlockAvoidanceHeuristics to avoid collisions
    """
    if policy_name == "shortest_path":
        # follows shortest path from src to destination at full speed
        policy = ShortestPathPolicy()
        obs_builder = FullEnvObservation() # obs_builder for policy
    elif policy_name == "deadlock_avoidance_heuristic":
        # baseline provide by flatland; follows shortest but with checks to make sure it isn't entering
        # track that will collide with another train
        policy = DeadlockAvoidanceHeuristics(seed=seed)
        obs_builder = FullEnvObservation()
    else:
        raise ValueError(f"No policy named {policy_name}")
    # return policy and obs_builder 
    return policy, obs_builder



    