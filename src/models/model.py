import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GINConv, SAGEConv
from src.data.decode import ARRIVED, ON_TIME, TIME, DELAY
from torch_geometric.loader import DataLoader
from collections import defaultdict
from sklearn.metrics import roc_auc_score, balanced_accuracy_score


### model architecture ### 

CONVS = ["gin", "rgcn_mean", "rgcn_max", "mlp"]
# valid convolutional layers

# predefined targets; scale is a constant that scales regression values for huber loss (derived experimentally)
TARGETS = {
    "arrived": {"y_col": ARRIVED, "pred": "binary"}, # whether or not train arrives
    "time": {"y_col": TIME, "pred": "regression", "scale": 100}, # time until arrival for each train
    "on_time": {"y_col": ON_TIME, "pred": "binary"}, # whether or not a train is on time
    "delay": {"y_col": DELAY, "pred": "regression", "scale": 20}, # how much train is delayed
}

def generate_conv(name, hidden_size, hidden_factor):
    """Generates a conv type for ablations. Defaults to rgcn_sum.
    name: string of conv type 
    hidden_size: hidden layer size for network
    hidden_factor: scales hidden dim of interior layer in 2 layer MLPs
    Return: nn.Module() of given conv type 
    """
    if name == "gin":
        # 2 layer MLP per relation
        mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_factor * hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_factor * hidden_size, hidden_size)
        )
        # GINConv for the relation
        return GINConv(mlp, train_eps=True)
    if name == "rgcn_max":
        # max aggregation within relation
        return SAGEConv(hidden_size, hidden_size, aggr="max")
    if name == "rgcn_mean":
        # mean aggregation within relation
        return SAGEConv(hidden_size, hidden_size, aggr="mean")
    # not a GNN conv, MLP baseline; no message passing 
    if name == "mlp":
        mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_factor * hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_factor * hidden_size, hidden_size)
        )
        return mlp
    # defaults to sum; not used in our final ablations 
    return SAGEConv(hidden_size, hidden_size, aggr="sum")
    

def generate_convs(conv, rel_types, hidden_size, hidden_factor=1):
    """Generates convs for each relation.
    conv: string giving conv type
    rel_tapes: list of relations in graph
    hidden_size: dimension of embeddings inputs and outputs
    hidden_factor: see generate conv
    """
    # specifies MLP baseline; generalizes to both agent and track prediction tasks 
    if conv == "mlp":
        out = nn.ModuleDict({node_type: generate_conv("mlp", hidden_size, hidden_factor) for node_type in ["agent", "track"]})
        return out 
    # dictionary of relations to graph convolutions
    out = {rel: generate_conv(conv, hidden_size, hidden_factor) for rel in rel_types}
    return HeteroConv(out)

def generate_bns(node_types, hidden_size):
    """helper to generate batch norm layers
    node_types: node types in graph 
    hidden_size: see generate_conv
    """
    return nn.ModuleDict({node_type: nn.BatchNorm1d(hidden_size) for node_type in node_types})

class InputEncoder(nn.Module):
    def __init__(self, in_features, hidden_size, pe_k=16, pe_sign="flip"):
        """InputEncoder is the encoder for nodes so all node-types have consistent feature dimension.
        in_features: dictionary mapping node types to their input feature dimension
        hidden_size: dimension HeteroGNN works with and of final none-embeddings
        pe_k: dimension of laplacian positional encoding to use
        pe_sign: ignorded if pe_k = 0; tells what transform to use for pe (either str(flip) or str(abs))
        """
        super().__init__()
        self.agent_dim = in_features["agent"]
        self.track_dim = in_features["track"]
        self.pe_k = pe_k
        self.pe_sign = pe_sign
        # normalization since features come in with different scales; robust for PPO where can't compute dataset stats to normalize
        self.batch_norm_agent = nn.BatchNorm1d(self.agent_dim)
        self.batch_norm_track = nn.BatchNorm1d(self.track_dim)
        # linear projections for node types
        self.encoder = nn.ModuleDict({
            "agent": nn.Linear(self.agent_dim, hidden_size),
            "track": nn.Linear(self.track_dim + self.pe_k, hidden_size)
        })

    def forward(self, batch):
        """Forward pass on batch of data.
        batch: PyG DataLoader batch of HeteroGraph data 
        Returns: map from node type to encoding 
        """
        x_agent = batch["agent"].x
        x_track = batch["track"].x
        x_agent = self.batch_norm_agent(x_agent)
        x_track = self.batch_norm_track(x_track)
        # include positional encoding for track nodes
        if self.pe_k:
            pe = batch["track"].pe[:, :self.pe_k]
            if self.pe_sign == "flip" and self.training:
                # random flips 
                flips = 2 * torch.randint(0, 2, (pe.shape[1],), dtype=torch.float, device=pe.device) - 1
                pe = pe * flips
            elif self.pe_sign == "abs":
                # absolute value
                pe = torch.abs(pe)
            x_track= torch.concat([x_track, pe], dim=1)
        # final linear layer
        out_agent = self.encoder["agent"](x_agent)
        out_track = self.encoder["track"](x_track)
        # node type to encoding dict 
        return {
            "agent": out_agent,
            "track": out_track
        }
    
class HeteroGNN(nn.Module):
    def __init__(self, node_types, rel_types, hidden_size, hidden_factor, num_layers, conv, dropout):
        """Defines a Hetero GNN using specified convolution, dropout, and residual connections to prevent oversmoothing.
        node_types: list of node types in graph
        rel_types: list of relation types in graph 
        hidden_size: size of hidden layers and final embedding 
        hidden_factor: factor to scale hidden_size by for hidden dimension in GIN's 2 layer MLP
        num_layers: number of layers
        conv: string giving convolution type 
        dropout: dropout parameter 
        """
        super().__init__()
        self.conv = conv
        self.node_types = node_types
        self.rel_types = rel_types
        self.num_layers = num_layers
        # convolutional layers 
        self.layers = nn.ModuleList([generate_convs(conv, rel_types, hidden_size, hidden_factor) for _ in range(num_layers)])
        # batch norms
        self.bns = nn.ModuleList([generate_bns(node_types, hidden_size) for _ in range(num_layers)])
        self.dropout = dropout

    def forward(self, x, edge_index_dict):
        """
        x: dict from node_type to feature matrix 
        edge_index_dict: dict from relation matrix to edge_index
        Returns: dict from node type to node embedding matrix for that node_type
        """
        out = x
        # iterate through layers
        for i in range(self.num_layers):
            # agent and track features 
            x_agent, x_track = out["agent"], out["track"]
            # if mlp no message passing and aggregation
            if self.conv == "mlp":
                x_agent_residual = self.layers[i]["agent"](x_agent)
                x_track_residual = self.layers[i]["track"](x_track)
            # otherwise apply convolution
            else:
                out = self.layers[i](out, edge_index_dict)
                x_agent_residual, x_track_residual = out["agent"], out["track"]
            # apply batchnorm
            x_agent_residual, x_track_residual = self.bns[i]["agent"](x_agent_residual), self.bns[i]["track"](x_track_residual)
            x_agent_residual, x_track_residual = F.relu(x_agent_residual), F.relu(x_track_residual) # activation function
            x_agent_residual = F.dropout(x_agent_residual, p=self.dropout, training=self.training)
            x_track_residual = F.dropout(x_track_residual, p=self.dropout, training=self.training)
            # skip connection
            out = {"agent": x_agent + x_agent_residual, "track": x_track + x_track_residual}
        return out 
    

class PredictionHeads(nn.Module):
    def __init__(self, hidden_size, target_sizes):
        """
        Prediction heads that take in embeddings from final graph layer to prediction heads
        hidden_size: same as before
        target_sizes: dict mapping targets to their size 
        """
        super().__init__()
        # ModuleDict of linear layers for each target
        self.linear = nn.ModuleDict({target: nn.Linear(hidden_size, out_dim) for target, out_dim in target_sizes.items()})

    def forward(self, x_agent):
        """
        Prediction head (we only use it for agents).
        x_agent: final node embeddings after HeteroGNN
        Returns map from target to prediction head output
        """
        out = {}
        for target, head in self.linear.items():
            # get rid of extra dimensionality 
            out[target] = head(x_agent).squeeze(-1)
        return out 
        

class Model(nn.Module):
    def __init__(self, node_types, rel_types, in_features, hidden_size, hidden_factor, num_layers, conv, dropout, pe_k, pe_sign, target_sizes):
        """Model class putting all pieces together: Encoder, HeteroGNN, Prediction Heads.
        node_types: list of node types
        rel_types: list relation tpes 
        in_features: dict from node types to input feature dimensionality 
        hidden_size: dimension embeddings in HeteroGNN
        hidden_factor: interior hidden dimension factor for MLPs in GIN and MLP setup
        num_layers: number of convolution layers
        conv: string of conv type
        dropout: dropout parameter
        pe_k: dimension of positional encoding for track nodes 
        pe_sign: "abs" or "flip" specifying transform for positional encodings
        target_sizes: dict from targets to output dimension for prediction head 
        """
        super().__init__()
        self.input_encoder = InputEncoder(in_features, hidden_size, pe_k, pe_sign)
        self.hetero_gnn = HeteroGNN(node_types, rel_types, hidden_size, hidden_factor, num_layers, conv, dropout)
        self.prediction_heads = PredictionHeads(hidden_size, target_sizes)

    def forward(self, batch):
        """
        batch: PyG DataLoader batch of HeteroGraph data 
        Returns: map from target to predictions for each node 
        """
        out = self.input_encoder(batch)
        out = self.hetero_gnn(out, batch.edge_index_dict)
        return self.prediction_heads(out["agent"])

### loss function ###

def compute_loss(batch, pred, weights={}, pos_weight=None):
    """
    compute_loss computes the loss for a batch of PyG dataset
    pred: output of prediction i.e. dict from target to predictions for each node
    weights: dict mapping target to how much to weight its loss by; default to even weighting for both losses
    pos_weight: float num negative samples / num positive samples in training data (for imbalanced data)
    Return:
        total loss: 0 dim tensor with total loss across objectives
        sub_losses: dict from target to each targets loss
    """
    total_loss, sub_losses = 0, {}
    # iterate through prediction heads
    for target, out in pred.items():
        # binary prediction or regression?
        binary = (TARGETS[target]["pred"] == "binary")
        scale = TARGETS[target]["scale"] if not binary else 1
        # column in G.nodes[node_type].y i.e. the columns of targets in dataset
        y_i = TARGETS[target]["y_col"]
        # target values (dim=1)
        y = batch["agent"].y[:, y_i]
        # filter out nan values (relevant for delays, time to arrival)
        mask = ~torch.isnan(y)
        if not mask.any():
            continue 
        # binary loss func
        if binary:
            loss = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        # huber for continuous to mitigate extreme tail values
        else:
            loss = torch.nn.HuberLoss()
        # get sublosses
        sub_loss = loss(out[mask], y[mask] / scale)
        sub_losses[target] = sub_loss
    # re-weight according to weights
    for target, sub_loss in sub_losses.items():
        # defaults to equal weighting 
        total_loss += sub_loss * weights.get(target, 1)
    return total_loss, sub_losses


### metrics and eval statistics for model ###

def collect_eval(model, data_loader: DataLoader, device):
    """
    Collects model predictions on dataset in data_loader
    data_loader: torch_geometric.loader DataLoader() object with batched graph data
    device: device to evaluate on
    Return: 
        pred_cat: cated predictions (dict target: torch.tensor with prediction)
        labels: true value across all features labeled in dataset:
        held: indicator for which trains were held (intervention)
    """

    model.eval() # no dropout
    # preds maps targets to prediction for that label
    preds, labels, held = defaultdict(list), [], []
    with torch.no_grad():
        # iterate through batchs
        for batch in data_loader:
            batch = batch.to(device)
            out = model(batch) # model predictions 
            # compile predictions in dict on cpu
            for target, val in out.items():
                preds[target].append(val.cpu())
            # append all the labels
            labels.append(batch["agent"].y.cpu())
            # extracts whether or not train was held i.e. recieved an intervention
            held.append((batch["agent"].x[:, -3] == 1).cpu())
    
    preds_cat = {}
    # concatenate predictions across batches create one big tensor for each target type
    for target, val in preds.items():
        preds_cat[target] = torch.concat(val)
    # return cated predictions, labels, and held indicator to compute metrics
    return preds_cat, torch.concat(labels), torch.concat(held)

def binary_loss(pred, label, pos_weight):
    """helper to compute binary loss.
    pred: tensor of prediction logits 
    label: tensor of labels 
    pos_weight: see compute_loss
    """
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    return loss(pred, label)

def huber_loss(pred, label, scale):
    """
    helper to compute huber loss
    pred: tensor of predictions
    label: tensor of true values for regression
    scale: float to rescale value for huber loss 
    """
    loss = torch.nn.HuberLoss()
    return loss(pred, label / scale)

def compute_binary_metrics(pred, y, pos_weight):
    """
    computes accuracy, roc_auc, balanced accuracy, positive rate, and loss based on prediction logits and targets.
    pred: torch.tensor of prediction logits for binary prediction task
    pos_weight: see compute_loss
    returns dict from metrics to values 
    """
    res = {}
    # filter out nan values (shouldn't generally be nan in binary prediction tasks)
    mask = ~torch.isnan(y)
    if mask.sum() == 0:
        return {}
    y = y[mask]

    # class predictions 
    bin_pred = (pred > 0).float()[mask]
    res["acc"] = (torch.mean((bin_pred == y).float())).item() # accuracy

    if y.unique().numel() == 2: # guard to avoid errors if only 1 type of label
        res["roc_auc"] = roc_auc_score(y, pred[mask]) # roc_auc
        res["bal_acc"] = balanced_accuracy_score(y, bin_pred) # balanced accuracy
    res["pos_rate"] = (y.mean()).item()
    res["loss"] = (binary_loss(pred[mask], y, pos_weight)).item() # compute loss 
    return res 

def compute_reg_metrics(pred, y, target):
    """
    Computes mae and loss based on regression prediction values and targets.
    pred: dim=1 torch.tensor of predictions
    y: dim=1 torch.tensor of target values
    target: the target variable we are trying to predict (string)
    returns dict from metric to target 
    """
    mask = ~torch.isnan(y)
    if mask.sum() == 0:
        return {}
    res = {}
    res["mae"] = (torch.mean((pred[mask] * TARGETS[target]["scale"] - y[mask]).abs())).item()
    res["loss"] = (huber_loss(pred[mask], y[mask], TARGETS[target]["scale"])).item()
    return res 

def compute_metrics(preds, labels, held, pos_weight):
    """Wrapper function of above helpers to collect all metrics in a single dictionary.
    preds: dict from targets to torch tensor of predictions for those targets
    labels: torch.tensor of all labels track in data (2 dim) with num columns = possible targets
    held: torch.tensor of which trains were held (1 dim)
    pos_weight: float num negative samples / num positive samples in training data (for imbalanced data)
    returns: dict mapping from "{target}/{trains subset}/{metric}" to value where trains_subset is either "all trains"
    "held" trains or not "held" trains
    
    """
    metrics = {}
    # iterate through each target and prediction
    for target, pred in preds.items():
        binary = (TARGETS[target]["pred"] == "binary")
        y = labels[:, TARGETS[target]["y_col"]]
        # binary target --> compute associated metrics 
        if binary:
            all_metrics = compute_binary_metrics(pred, y, pos_weight)
            held_metrics = compute_binary_metrics(pred[held], y[held], pos_weight)
            not_held_metrics = compute_binary_metrics(pred[~held], y[~held], pos_weight)
            for metric in ["acc", "roc_auc", "bal_acc", "pos_rate", "loss"]:
                metrics[f"{target}/all/{metric}"] = all_metrics.get(metric, float("nan"))
                metrics[f"{target}/held/{metric}"] = held_metrics.get(metric, float("nan"))
                metrics[f"{target}/not_held/{metric}"] = not_held_metrics.get(metric, float("nan"))
        # regression target --> compute associated metrics 
        else:
            all_metrics = compute_reg_metrics(pred, y, target)
            held_metrics = compute_reg_metrics(pred[held], y[held], target)
            not_held_metrics = compute_reg_metrics(pred[~held], y[~held], target)
            for metric in ["mae", "loss"]:
                metrics[f"{target}/all/{metric}"] = all_metrics.get(metric, float("nan"))
                metrics[f"{target}/held/{metric}"] = held_metrics.get(metric, float("nan"))
                metrics[f"{target}/not_held/{metric}"] = not_held_metrics.get(metric, float("nan"))

    return metrics 

    
        








    





            






