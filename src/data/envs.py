from flatland.env_generation.env_generator import env_generator
from flatland.envs.observations import FullEnvObservation

from .config import Config

def make_env(seed, config: Config, post_seed=None, obs_builder=None):
    """Takes in a seed and configuration and obs_builder. RL policy requires a custom obs_builder
    so we take it in as a parameter."""

    if not obs_builder:
        obs_builder = FullEnvObservation()

    speed_ratios = {
        1.0: config.speed_ratios[0], 
        0.5: config.speed_ratios[1],
        0.33: config.speed_ratios[2],
        0.25: config.speed_ratios[3]
    }
    
    try:
        env, obs, _ = env_generator(
        n_agents=config.n_agents, 
        x_dim=config.x_dim,
        y_dim=config.y_dim,
        n_cities=config.n_cities,
        max_rail_pairs_in_city=config.max_rail_pairs_in_city,
        grid_mode=config.grid_mode,
        max_rails_between_cities=config.max_rails_between_cities,
        malfunction_duration_min=config.malfunction_duration_min,
        malfunction_duration_max=config.malfunction_duration_max,
        malfunction_interval=config.malfunction_interval,
        speed_ratios=speed_ratios,
        line_length=config.line_length,
        seed=seed,
        post_seed=post_seed,
        obs_builder_object=obs_builder)
    except IndexError:
        return None
    
    return env, obs


    