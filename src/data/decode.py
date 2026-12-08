import torch
from src.graph.rail_encoding import TrackGraphs
from src.graph.train_encoding import TrainGraphs
from src.graph.pyg_encoding import convert_to_pyg, track_feat_lossless, track_feat_condensed_digraph, track_feat_undirected, track_feat_undirected_condensed
from torch_geometric.data import HeteroData
import os 
from .data_generator import get_path, load_result
import argparse

ARRIVED, ON_TIME, TIME, DELAY = 0, 1, 2, 3
FORMULATIONS = ["lossless_directed", "condensed_directed", "lossless_undirected", "condensed_undirected"]

def snap_to_tracks_nx(raw):
    track_graphs = TrackGraphs(raw["grid"])
    return track_graphs

def snap_to_trains_nx(track_graphs, snap, raw, near_cnt, heading):
    train_graph = TrainGraphs(track_graphs, snap["agents"], raw["dist"], snap["t"], raw["max_steps"], near_cnt, heading)
    return train_graph 

def snap_to_trains_pyg(train_graph: TrainGraphs, formulation):
    G, feat_fn, directed = None, None, None
    if formulation == "lossless_directed":
        G = train_graph.lossless_trains_digraph_G
        feat_fn = track_feat_lossless
        directed = True
    elif formulation == "condensed_directed":
        G = train_graph.condensed_trains_digraph_G
        feat_fn = track_feat_condensed_digraph
        directed = True
    elif formulation == "lossless_undirected":
        G = train_graph.undirected_trains_graph_G
        feat_fn = track_feat_undirected
        directed = False
    elif formulation == "condensed_undirected":
        G = train_graph.undirected_condensed_trains_graph_G
        feat_fn = track_feat_undirected_condensed
        directed = False
    else:
        raise ValueError(f"{formulation} is not a valid graph type")
    
    still_moving = False
    for _, attr in G.nodes(data=True):
        if attr["ntype"] == "agent":
            still_moving=True
            break
    if not still_moving:
        return None  
    
    return convert_to_pyg(G, feat_fn, directed)

def make_pyg_graph(base_data: HeteroData, holds, res, baseline, t, max_steps, seed):
    data = base_data.clone()
    x = data["agent"].x

    handles = data["agent"].handle.tolist()
    handle_to_row = {handle: i for i, handle in enumerate(handles)}
    perturb_x = torch.zeros((x.shape[0], 3), dtype=torch.float)
    for handle, perturb_t in holds.items():
        perturb_x[handle_to_row[handle], 0] = 1
        perturb_x[handle_to_row[handle], 1] = perturb_t/max_steps

    for handle in handles:
        perturb_x[handle_to_row[handle], 2] = t/max_steps

    data["agent"].x = torch.concat([x, perturb_x], dim=1)

    y = torch.zeros((x.shape[0], 4), dtype=torch.float)
    for handle in handles:
        val = res[handle]
        arrived = True if val["arrival_time"] is not None else False
        on_time = val["on_time"] 
        time = val["arrival_time"] - t if arrived else torch.nan
        delay = val["arrival_time"] - baseline[handle]["arrival_time"] if arrived and baseline[handle]["arrival_time"] is not None else torch.nan
        y[handle_to_row[handle], ARRIVED] = arrived
        y[handle_to_row[handle], ON_TIME] = on_time
        y[handle_to_row[handle], TIME] = time
        y[handle_to_row[handle], DELAY] = delay

    data["agent"].y = y
    hold_train, perturb_t = next(iter(holds.items())) if holds else (-1, 0)
    data.seed, data.t, data.hold_handle, data.hold_t = torch.tensor([seed]), torch.tensor([t]), torch.tensor([hold_train]), torch.tensor([perturb_t]), 
    return data

def processed_path(out_dir, policy_name, formulation, seed):
    path = os.path.join(out_dir, policy_name, formulation, f"layout_{seed:05d}.pt")
    return path

def save_graphs(graphs, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(graphs, tmp)
    os.replace(tmp, path)

def proccess_seed(seed, policy_name, formulations, raw_dir, out_dir, near_cnt, heading=False):
    to_proccess = []
    for formulation in formulations:
        if not os.path.exists(processed_path(out_dir, policy_name, formulation, seed)):
            to_proccess.append(formulation)
    if not to_proccess:
        return {"seed": seed, "status": "already_exists"}
    
    raw_path = get_path(raw_dir, policy_name, seed)
    if not os.path.exists(raw_path):
        return {"seed": seed, "status": "missing"}
    
    try:
        raw = load_result(raw_path)
        formulations_map = {formulation: [] for formulation in to_proccess}
        baseline = raw["snapshots"][0]["perturbed"][0]["res"]
        track_graphs = snap_to_tracks_nx(raw)
        max_steps = raw["max_steps"]
        for snap in raw["snapshots"]:
            t = snap["t"]
            train_graphs = snap_to_trains_nx(track_graphs, snap, raw, near_cnt, heading)
            for formulation in to_proccess:
                base_data = snap_to_trains_pyg(train_graphs, formulation)
                if base_data is not None:
                    formulations_map[formulation].append(make_pyg_graph(base_data, {}, baseline, baseline, t, max_steps, seed))
                    for perturbed in snap["perturbed"]:
                        holds = perturbed["hold"]
                        if not holds:
                            continue
                        res = perturbed["res"]
                        data = make_pyg_graph(base_data, holds, res, baseline, t, max_steps, seed)
                        formulations_map[formulation].append(data)
        for formulation, graphs in formulations_map.items():
            path = processed_path(out_dir, policy_name, formulation, seed)
            save_graphs(graphs, path)
        return {"seed": seed, "status": "saved"}
    except Exception:
        return {"seed": seed, "status": "error"}
    
def proccess_batch(seeds, policy_name, formulations, raw_dir, out_dir, near_cnt, heading=False):
    statuses = {"already_exists": 0, "missing": 0, "saved": 0, "error": 0}
    for seed in seeds:
        out = proccess_seed(seed, policy_name, formulations, raw_dir, out_dir, near_cnt, heading)
        statuses[out["status"]] += 1
        if out["status"] == "error":
            print(f"{seed} error")
    print(statuses)
    return statuses

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="shortest_path")
    parser.add_argument("--seeds", nargs=2, type=int, required=True)
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--formulations", nargs="+", default=FORMULATIONS, choices=FORMULATIONS)
    parser.add_argument("--near-cnt", type=int, default=3)
    parser.add_argument("--heading", action="store_true")
    args = parser.parse_args()

    proccess_batch(range(*args.seeds), args.policy, args.formulations, args.raw, args.out, args.near_cnt, args.heading)


    












