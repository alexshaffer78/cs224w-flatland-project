
from src.data.dataset import FlatlandOutcomeDataset, SPLITS
from src.models.model import TARGETS, Model, compute_loss, collect_eval, compute_metrics
from torch_geometric.data import HeteroData
import torch
from collections import defaultdict
import os, json, time, random
import numpy as np
from dataclasses import asdict
from torch_geometric.loader import DataLoader

POLICY_SHORT = {"deadlock_avoidance_heuristic": "dla", "shortest_path": "sp"}

# before running these scripts make sure you have run data/decode.py to produce graphs representations

def run_name(cfg):
    """cfg: RunCfg()"""
    name = f"{cfg.layout}-{POLICY_SHORT[cfg.policy]}-{cfg.formulation}-{cfg.mode}-{cfg.conv}-l{cfg.num_layers}-h{cfg.hidden_size}-s{cfg.train_seed}" 
    if cfg.extra:
        name += f"-{cfg.extra}"
    return name 

def build_datasets(cfg):
    """build PyG data from cfg: RunCfg()"""
    train = FlatlandOutcomeDataset(cfg.pyg_root, cfg.layout, cfg.policy, cfg.formulation, "train", cfg.mode, source_dir=cfg.source_dir, pe_k=cfg.pe_k)
    val = FlatlandOutcomeDataset(cfg.pyg_root, cfg.layout, cfg.policy, cfg.formulation, "val", cfg.mode, source_dir=cfg.source_dir, pe_k=cfg.pe_k)
    test = FlatlandOutcomeDataset(cfg.pyg_root, cfg.layout, cfg.policy, cfg.formulation, "test", cfg.mode, source_dir=cfg.source_dir, pe_k=cfg.pe_k)
    return train, val, test

def set_seed(seed):
    """sets seed for training runs for replicability"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def compute_pos_weight(train_ds, target):
    """uses train data to compute pos_weight for imbalanced data"""
    y = train_ds._data["agent"].y[:, TARGETS[target]["y_col"]]
    mask = ~torch.isnan(y)
    y = y[mask]
    return torch.tensor([(y == 0).sum()/(y == 1).sum()], dtype=torch.float)

def build_model(cfg, g: HeteroData):
    """
    Builds model specified by cfg (RunCfg())
    g: HeteroData (HeteroGrad from dataset to compute node_types and rel_types)
    """
    node_types, rel_types = g.metadata()
    # get in_features dict 
    in_features = {node_type: g[node_type].x.shape[1] for node_type in node_types}
    target_sizes = {target: 1 for target in cfg.targets}

    # specify GNN model according to config
    model = Model(node_types=node_types,
        rel_types=rel_types,
        in_features=in_features,
        hidden_size=cfg.hidden_size,
        hidden_factor=cfg.hidden_factor,
        num_layers=cfg.num_layers,
        conv = cfg.conv,
        dropout=cfg.dropout,
        pe_k = cfg.pe_k,
        pe_sign= cfg.pe_sign,
        target_sizes=target_sizes
    )

    return model

def train_epoch(model, loader, optim, device, pos_weight, loss_weights, max_batches=None):
    """
    Trains for a single epoch.
    model: model (nn.Module())
    loader: PyG dataloader
    optim: optimizer (we use Adam)
    device: device for training to run on
    pos_weight, loss_weights from models/model.py
    max_batches: for early stopping in dry testing runs 
    """
    model.train()
    tot_loss, all_losses, n = 0, defaultdict(float), 0
    # iterate batched data
    for batch in loader:
        if max_batches and max_batches == n:
            break
        batch = batch.to(device)
        pred = model(batch)
        loss, sub_losses = compute_loss(batch, pred, loss_weights, pos_weight.to(device))
        optim.zero_grad()
        loss.backward()
        optim.step()
        n += 1
        tot_loss += loss.item()
        for target, sub_loss in sub_losses.items():
            all_losses[target] += sub_loss.item()
    # res logs losses
    res = {"train/loss": tot_loss/n}
    for target, sub_loss in all_losses.items():
        res[f"train/loss/{target}"] = sub_loss/n
    return res

def eval_split(model, loader, device, pos_weight, loss_weights):
    """
    Performs eval run on data
    for parameters see train_epoch()
    """
    preds, labels, held = collect_eval(model, loader, device)
    metrics = compute_metrics(preds, labels, held, pos_weight)
    loss = 0
    for target in preds:
        loss += metrics[f"{target}/all/loss"] * loss_weights.get(target, 1)
    # metrics stores data from evalue run (for keys see compute_metrics)
    return metrics, loss, preds, labels, held

def write_json(path, obj, indent=2):
    """Helper to write to json file"""
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent)
        

def train(cfg, commit_fn = lambda: None):
    """
    Trains model according to RunCfg()
    commit_fn is necessary for modal to commit data to volumes 
    For local training: leave as none
    For modal training: volume.commit() 
    
    """
    set_seed(cfg.train_seed) # fix seed for replicability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # directory for all run data 
    run_dir = os.path.join(cfg.out_root, run_name(cfg))
    os.makedirs(run_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    if os.path.exists(metrics_path):
        os.remove(metrics_path)

    train_ds, val_ds, test_ds = build_datasets(cfg) # build the datasets need
    # dataloaders for train, val, test split
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, persistent_workers=cfg.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, persistent_workers=cfg.num_workers > 0)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, persistent_workers=cfg.num_workers > 0)

    # log run info 
    pos_weight = compute_pos_weight(train_ds, cfg.pos_weight_target)
    model = build_model(cfg, train_ds[0]).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    n_params = sum(p.numel() for p in model.parameters())
    write_json(os.path.join(run_dir, "config.json"), asdict(cfg))
    run_info = {
        "run_name": run_name(cfg),
        "pos_weight": pos_weight.item(),
        "n_params": n_params,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds),
    }
    write_json(os.path.join(run_dir, "run_info.json"), run_info)
    commit_fn()

    # track best val loss, worse tracks how many of the most recent runs have had worse val loss than best
    best_loss, best_epoch, worse = float("inf"), -1, 0
    for epoch in range(cfg.max_epochs):
        # train for an epoch and evaluate
        train_losses = train_epoch(model, train_loader, optim, device, pos_weight.to(device), cfg.loss_weights, cfg.max_batches)
        metrics, val_loss, _, _, _ = eval_split(model, val_loader, device, pos_weight, cfg.loss_weights)
        val_metrics = {f"val/{key}": value for key, value in metrics.items()}
        
        # add val metrics to log
        res = {"epoch": epoch,
            **train_losses,
            "val/loss": val_loss,
            **val_metrics
        }
        with open(metrics_path, "a") as f:
            f.write(json.dumps(res) + "\n")

        # save best model
        if val_loss < best_loss:
            best_loss, best_epoch, worse = val_loss, epoch, 0
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
        else:
            worse += 1

        # training metrics
        auroc = metrics.get("on_time/all/roc_auc", float("nan"))
        mae = metrics.get("time/all/mae", float("nan"))
        train_loss = res['train/loss']
        print(f"epoch {epoch}: train {train_loss}, val {val_loss}, auroc {auroc}, mae {mae}")
        commit_fn()
        if worse >= cfg.stop_early_worse:
            # early stopping condition for training
            print(f"early stop at epoch {epoch}, best epoch {best_epoch}")
            break
    
    # load best model and evaluate on test data
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))
    metrics, test_loss, test_preds, test_labels, test_held = eval_split(model, test_loader, device, pos_weight, cfg.loss_weights)
    test_metrics = {f"test/{key}": value for key, value in metrics.items()}
    res = {"best_epoch": best_epoch,
            "test/loss": test_loss,
            **test_metrics
    }
    # write everything to logs
    write_json(os.path.join(run_dir, "test_metrics.json"), res)
    torch.save({"preds": test_preds, "labels": test_labels, "held": test_held}, os.path.join(run_dir, "test_predictions.pt"))
    run_info["best_epoch"] = best_epoch
    write_json(os.path.join(run_dir, "run_info.json"), run_info)
    commit_fn()
    return run_dir








  