from dataclasses import dataclass

@dataclass
class RLCfg:
    # env
    layout: str = "30x30_5"
    formulation: str = "condensed_undirected"
    train_seeds: tuple = (0, 1200)
    eval_seeds: tuple = (1200, 1350)
    num_eval: int = 20

    # model
    conv: str = "gin"
    num_layers: int = 4
    hidden_size: int = 128
    hidden_factor: int = 1
    dropout: float = 0.0
    pe_k: int = 16
    pe_sign: str = "flip"

    # PPO
    lr: float = 3e-4
    gamma: float = 0.999
    min_steps: int = 2048
    epochs: int = 4
    minibatch_graphs: int = 64
    clip: float = 0.2
    ent_coef: float = 0.03
    max_grad_norm: float = 0.5

    # run
    max_steps: int = 1_000_000
    time_limit_h: float = 9.0
    eval_every: int = 10
    ckpt_every: int = 10
    seed: int = 0
    out_root: str = "rl_results" # "/data/rl_results" on Modal
    extra: str = ""
    config_dir: str = "/root/configs"
    out_root: str = "/data/rl_results"