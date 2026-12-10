from dataclasses import dataclass

@dataclass
class Config:
    """ Class storing environment configuration"""
    # env configs 
    n_agents: int = 5 # number of train agents
    x_dim: int = 30 # number of cols in the env
    y_dim: int =30 # number of rows in the env; length 1 track segments (r, c) are a subset of x_dim times y_dim
    n_cities: int =2 # cities add congestion to rail network
    max_rail_pairs_in_city: int = 4 # adds congestion to rail network
    grid_mode: bool =False # adds more regular grid structure to network
    max_rails_between_cities: int=2 # controls congestion
    malfunction_duration_min: int=20 # min number of environment timesteps for train to malfunction
    malfunction_duration_max: int=50 # max number of environment timesep for train malfunction; sampled uniformly
    malfunction_interval: int=540 # breaking down model as poisson; 540 Flatland env default
    speed_ratios: tuple= (0.25, 0.25, 0.25, 0.25) # probability of train have speed 1x, 0.5x, 0.33x, 0.25x max speed, respectively
    line_length: int =2 # train's line length, 2 means single src and destination

    # intervention configs
    hold_times: tuple = (20, 30, 40, 50) # possible length of time we hold each train
    perturb_num_trains: int = 4 # for each graph layout x hold times we run perturb_num_trains x interventions simulations randomly selecting one train to perturb
    interventions: int = 5 # independent i.e. how often we fork (only one intervention per episode)
    # these are the times when trains are generally moving in the environment and perturbations cause knock on effects
    perturb_start: float = 0.2 # frac of max steps when to start perturbing
    perturb_end: float = 0.6 # frac of max steps when to end perturbing


