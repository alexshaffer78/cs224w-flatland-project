import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GINConv, SAGEConv, MLP
from src.data.decode import ARRIVED, ON_TIME, TIME, DELAY
from torch_geometric.loader import DataLoader
from collections import defaultdict
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

CONVS = ["gin", "rgcn_mean", "rgcn_max", "mlp"]

TARGETS = {
    "arrived": {"y_col": ARRIVED, "pred": "binary"}, # whether or not train arrives
    "time": {"y_col": TIME, "pred": "regression", "scale": 100}, # time until arrival for each train
    "on_time": {"y_col": ON_TIME, "pred": "binary"}, # whether or not a train is on time
    "delay": {"y_col": DELAY, "pred": "regression", "scale": 20}, # how much train is delayed
}

def generate_conv(name, hidden_size, hidden_factor):
    """Generates a conv type for ablations. Defaults to rgnc_mean."""
    if name == "gin":
        mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_factor * hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_factor * hidden_size, hidden_size)
        )
        return GINConv(mlp, train_eps=True)
    if name == "rgcn_max":
        return SAGEConv(hidden_size, hidden_size, aggr="max")
    if name == "rgcn_mean":
        return SAGEConv(hidden_size, hidden_size, aggr="mean")
    if name == "mlp":
        mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_factor * hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_factor * hidden_size, hidden_size)
        )
        return mlp
    
    return SAGEConv(hidden_size, hidden_size, aggr="sum")
    

def generate_convs(conv, rel_types, hidden_size, hidden_factor=1):
    """Generates convs for a single message passing operation"""
    if conv == "mlp":
        out = nn.ModuleDict({node_type: generate_conv("mlp", hidden_size, hidden_factor) for node_type in ["agent", "track"]})
        return out 
    out = {rel: generate_conv(conv, hidden_size, hidden_factor) for rel in rel_types}
    return HeteroConv(out)

def generate_bns(node_types, hidden_size):
    return nn.ModuleDict({node_type: nn.BatchNorm1d(hidden_size) for node_type in node_types})

class InputEncoder(nn.Module):
    def __init__(self, in_features, hidden_size, pe_k=16, pe_sign="flip"):
        super().__init__()
        self.agent_dim = in_features["agent"]
        self.track_dim = in_features["track"]
        self.pe_k = pe_k
        self.pe_sign = pe_sign
        self.batch_norm_agent = nn.BatchNorm1d(self.agent_dim)
        self.batch_norm_track = nn.BatchNorm1d(self.track_dim)
        self.encoder = nn.ModuleDict({
            "agent": nn.Linear(self.agent_dim, hidden_size),
            "track": nn.Linear(self.track_dim + self.pe_k, hidden_size)
        })

    def forward(self, batch):
        x_agent = batch["agent"].x
        x_track = batch["track"].x
        x_agent = self.batch_norm_agent(x_agent)
        x_track = self.batch_norm_track(x_track)
        if self.pe_k:
            pe = batch["track"].pe[:, :self.pe_k]
            if self.pe_sign == "flip" and self.training:
                flips = 2 * torch.randint(0, 2, (pe.shape[1],), dtype=torch.float, device=pe.device) - 1
                pe = pe * flips
            elif self.pe_sign == "abs":
                pe = torch.abs(pe)
            x_track= torch.concat([x_track, pe], dim=1)
        out_agent = self.encoder["agent"](x_agent)
        out_track = self.encoder["track"](x_track)
        return {
            "agent": out_agent,
            "track": out_track
        }
    
class HeteroGNN(nn.Module):
    """Defines a Hetero GNN using specified convolution, dropout, and residual connections to prevent oversmoothing."""
    def __init__(self, node_types, rel_types, hidden_size, hidden_factor, num_layers, conv, dropout):
        super().__init__()
        self.conv = conv
        self.node_types = node_types
        self.rel_types = rel_types
        self.num_layers = num_layers
        self.layers = nn.ModuleList([generate_convs(conv, rel_types, hidden_size, hidden_factor) for _ in range(num_layers)])
        self.bns = nn.ModuleList([generate_bns(node_types, hidden_size) for _ in range(num_layers)])
        self.dropout = dropout

    def forward(self, x, edge_index_dict):
        out = x
        for i in range(self.num_layers):
            x_agent, x_track = out["agent"], out["track"]
            if self.conv == "mlp":
                x_agent_residual = self.layers[i]["agent"](x_agent)
                x_track_residual = self.layers[i]["track"](x_track)
                
            else:
                out = self.layers[i](out, edge_index_dict)
                x_agent_residual, x_track_residual = out["agent"], out["track"]
            x_agent_residual, x_track_residual = self.bns[i]["agent"](x_agent_residual), self.bns[i]["track"](x_track_residual)
            x_agent_residual, x_track_residual = F.relu(x_agent_residual), F.relu(x_track_residual)
            x_agent_residual = F.dropout(x_agent_residual, p=self.dropout, training=self.training)
            x_track_residual = F.dropout(x_track_residual, p=self.dropout, training=self.training)
            out = {"agent": x_agent + x_agent_residual, "track": x_track + x_track_residual}
        return out 
    

class PredictionHeads(nn.Module):
    def __init__(self, hidden_size, target_sizes):
        super().__init__()
        self.linear = nn.ModuleDict({target: nn.Linear(hidden_size, out_dim) for target, out_dim in target_sizes.items()})

    def forward(self, x_agent):
        out = {}
        for target, head in self.linear.items():
            out[target] = head(x_agent).squeeze(-1)
        return out 
        

class Model(nn.Module):
    def __init__(self, node_types, rel_types, in_features, hidden_size, hidden_factor, num_layers, conv, dropout, pe_k, pe_sign, target_sizes):
        super().__init__()
        self.input_encoder = InputEncoder(in_features, hidden_size, pe_k, pe_sign)
        self.hetero_gnn = HeteroGNN(node_types, rel_types, hidden_size, hidden_factor, num_layers, conv, dropout)
        self.prediction_heads = PredictionHeads(hidden_size, target_sizes)

    def forward(self, batch):
        out = self.input_encoder(batch)
        out = self.hetero_gnn(out, batch.edge_index_dict)
        return self.prediction_heads(out["agent"])

def compute_loss(batch, pred, weights={}, pos_weight=None):
    total_loss, sub_losses = 0, {}
    for target, out in pred.items():
        binary = (TARGETS[target]["pred"] == "binary")
        scale = TARGETS[target]["scale"] if not binary else 1
        y_i = TARGETS[target]["y_col"]
        y = batch["agent"].y[:, y_i]
        mask = ~torch.isnan(y)
        if not mask.any():
            continue 
        if binary:
            loss = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            loss = torch.nn.HuberLoss()
        sub_loss = loss(out[mask], y[mask] / scale)
        sub_losses[target] = sub_loss
    for target, sub_loss in sub_losses.items():
        total_loss += sub_loss * weights.get(target, 1)
    return total_loss, sub_losses


def collect_eval(model, data_loader: DataLoader, device):
    model.eval()
    preds, labels, held = defaultdict(list), [], []
    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)
            out = model(batch)
            for target, val in out.items():
                preds[target].append(val.cpu())
            labels.append(batch["agent"].y.cpu())
            held.append((batch["agent"].x[:, -3] == 1).cpu())
    
    preds_cat = {}
    for target, val in preds.items():
        preds_cat[target] = torch.concat(val)
    return preds_cat, torch.concat(labels), torch.concat(held)

def binary_loss(pred, label, pos_weight):
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    return loss(pred, label)

def huber_loss(pred, label, scale):
    loss = torch.nn.HuberLoss()
    return loss(pred, label / scale)

def compute_binary_metrics(pred, y, pos_weight):
    res = {}
    mask = ~torch.isnan(y)
    if mask.sum() == 0:
        return {}
    y = y[mask]
    bin_pred = (pred > 0).float()[mask]
    res["acc"] = (torch.mean((bin_pred == y).float())).item()
    if y.unique().numel() == 2:
        res["roc_auc"] = roc_auc_score(y, pred[mask])
        res["bal_acc"] = balanced_accuracy_score(y, bin_pred)
    res["pos_rate"] = (y.mean()).item()
    res["loss"] = (binary_loss(pred[mask], y, pos_weight)).item()
    return res 

def compute_reg_metrics(pred, y, target):
    mask = ~torch.isnan(y)
    if mask.sum() == 0:
        return {}
    res = {}
    res["mae"] = (torch.mean((pred[mask] * TARGETS[target]["scale"] - y[mask]).abs())).item()
    res["loss"] = (huber_loss(pred[mask], y[mask], TARGETS[target]["scale"])).item()
    return res 

def compute_metrics(preds, labels, held, pos_weight):
    metrics = {}
    for target, pred in preds.items():
        binary = (TARGETS[target]["pred"] == "binary")
        y = labels[:, TARGETS[target]["y_col"]]
        if binary:
            all_metrics = compute_binary_metrics(pred, y, pos_weight)
            held_metrics = compute_binary_metrics(pred[held], y[held], pos_weight)
            not_held_metrics = compute_binary_metrics(pred[~held], y[~held], pos_weight)
            for metric in ["acc", "roc_auc", "bal_acc", "pos_rate", "loss"]:
                metrics[f"{target}/all/{metric}"] = all_metrics.get(metric, float("nan"))
                metrics[f"{target}/held/{metric}"] = held_metrics.get(metric, float("nan"))
                metrics[f"{target}/not_held/{metric}"] = not_held_metrics.get(metric, float("nan"))

        else:
            all_metrics = compute_reg_metrics(pred, y, target)
            held_metrics = compute_reg_metrics(pred[held], y[held], target)
            not_held_metrics = compute_reg_metrics(pred[~held], y[~held], target)
            for metric in ["mae", "loss"]:
                metrics[f"{target}/all/{metric}"] = all_metrics.get(metric, float("nan"))
                metrics[f"{target}/held/{metric}"] = held_metrics.get(metric, float("nan"))
                metrics[f"{target}/not_held/{metric}"] = not_held_metrics.get(metric, float("nan"))

    return metrics 

    
        








    





            






