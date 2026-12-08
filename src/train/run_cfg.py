from dataclasses import dataclass, field

@dataclass
class RunCfg:
    # data config
    layout: str = "40x40_20"
    policy: str = "deadlock_avoidance_heuristic"
    formulation: str = "condensed_directed"
    mode: str = "factual"
    pyg_root: str = "/data/pyg_datasets"
    source_dir: str ="/data/processed"
    pe_k: int=16
    # model
    conv: str = "gin"
    num_layers: int = 4
    hidden_size: int = 128
    hidden_factor: int = 1
    dropout: float = 0.1
    pe_sign: str = "flip"
    targets: tuple = ("on_time", "time")
    # training
    lr: float = 0.001
    batch_size: int = 32
    max_epochs: int = 20
    stop_early_worse: int = 3
    loss_weights: dict = field(default_factory=dict)
    pos_weight_target: str = "on_time"
    train_seed: int = 0
    max_batches: int|None = None
    num_workers: int = 0
    # output
    out_root: str = "/data/results"
    extra: str = ""