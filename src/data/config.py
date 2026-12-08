from dataclasses import dataclass

@dataclass
class Config:
    # env configs 
    n_agents: int = 5
    x_dim: int = 30
    y_dim: int =30
    n_cities: int =2
    max_rail_pairs_in_city: int = 4
    grid_mode: bool =False
    max_rails_between_cities: int=2
    malfunction_duration_min: int=20
    malfunction_duration_max: int=50
    malfunction_interval: int=540
    speed_ratios: tuple= (0.25, 0.25, 0.25, 0.25)
    line_length: int =2

    # intervention configs
    hold_times: tuple = (20, 30, 40, 50)
    perturb_num_trains: int = 4
    interventions: int = 5 # independent i.e. how often we fork (only one intervention per episode)
    perturb_start: float = 0.2 # frac of max steps when to start perturbing
    perturb_end: float = 0.6 # frac of max steps when to end perturbing


