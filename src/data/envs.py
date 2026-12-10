from flatland.env_generation.env_generator import env_generator
from flatland.envs.observations import FullEnvObservation

from .config import Config

def make_env(seed, config: Config, post_seed=None, obs_builder=None):
    """Takes in a seed and configuration and obs_builder. Different policies require different
    obs_builder from flatland.envs.observations.
    seed: seed to generate random Flatlands environment 
    post_seed: randomizes malfunctions etc when Flatland environment reset; generally just pass as none
    config: from data.config.py dataclass of type Config specifying track layout  
    obs_builder: from flatland.envs.observations computes observation from environment 
    """

    # default to FullEnvObservation
    if not obs_builder:
        obs_builder = FullEnvObservation()

    # construct speed ratios from config key is frac max speed, value is probability of train being assigned that speed
    speed_ratios = {
        1.0: config.speed_ratios[0], 
        0.5: config.speed_ratios[1],
        0.33: config.speed_ratios[2],
        0.25: config.speed_ratios[3]
    }
    
    try:
        # use Flatland's own env generator to generate environment according the given specifications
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
    except IndexError: # protect from bad seed for which Flatland Env fails to generate environment
        return None
    
    # return env and obs from the environment (both from Flatland Env)
    return env, obs


    