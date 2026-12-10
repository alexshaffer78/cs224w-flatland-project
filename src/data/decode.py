import torch
from src.graph.rail_encoding import TrackGraphs
from src.graph.train_encoding import TrainGraphs
from src.graph.pyg_encoding import convert_to_pyg, track_feat_lossless, track_feat_condensed_digraph, track_feat_undirected, track_feat_undirected_condensed
from torch_geometric.data import HeteroData
import os 
from .data_generator import get_path, load_result
import argparse

ARRIVED, ON_TIME, TIME, DELAY = 0, 1, 2, 3 # columns of G.nodes["agents"].y containing each outcome
FORMULATIONS = ["lossless_directed", "condensed_directed", "lossless_undirected", "condensed_undirected"]

def snap_to_tracks_nx(raw):
    """
    convert dict raw into track_graph 
    raw: generator() in data_generator.py return dict
    Return: TrackGraphs() object 
    """
    track_graphs = TrackGraphs(raw["grid"])
    return track_graphs

def snap_to_trains_nx(track_graphs, snap, raw, near_cnt, heading):
    """
    convert dict raw into train_graph 
    track_graphs: TrackGraphs() for environment
    snap: get_snapshot() output dict from given timestep
    raw: generator() in data_generator.py return dict
    heading: bool to store wheter or not to include heading in train features (doing so reduces inductive capacity)
    Returns: TrainGraph() object at a given timestep
    """
    train_graph = TrainGraphs(track_graphs, snap["agents"], raw["dist"], snap["t"], raw["max_steps"], near_cnt, heading)
    return train_graph 

def snap_to_trains_pyg(train_graph: TrainGraphs, formulation):
    """
    wrapper for convert_to_pyg from graph/pyg_encoding
    train_graph: TrainGraphs() objection
    formulation: one of formulations in FORMULATION (string)
    """
    G, feat_fn, directed = None, None, None
    # chooses the correct feature extraction function for desired formulation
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
    
    # check to make sure some trains are still moving
    # if they are not, nothing to predict 
    still_moving = False
    for _, attr in G.nodes(data=True):
        if attr["ntype"] == "agent":
            still_moving=True
            break
    if not still_moving:
        return None  
    
    # final PyG conversion
    return convert_to_pyg(G, feat_fn, directed)

def make_pyg_graph(base_data: HeteroData, holds, res, baseline, t, max_steps, seed):
    """
    Adds in perturbation and hold features for agent nodes.
    base_data: HeteroData object with agent and track nodes --> output of convert_to_pyg
    holds: holds dict key agent handle int, value hold length 
    res: dict of agent handle to dict keyed arrival_time and on_time
    baseline: dict of agent handle to dict keyed arrival_time and on_time from baseline env run
    t: time of invertention
    max_steps: max steps possible in environment
    seed: seed used to generate layout
    """
    data = base_data.clone()
    x = data["agent"].x

    # get list of handles
    handles = data["agent"].handle.tolist()
    # map handles to row x
    handle_to_row = {handle: i for i, handle in enumerate(handles)}
    # matrix to hold additional features
    perturb_x = torch.zeros((x.shape[0], 3), dtype=torch.float)
    for handle, perturb_t in holds.items():
        perturb_x[handle_to_row[handle], 0] = 1 # indicates held
        perturb_x[handle_to_row[handle], 1] = perturb_t/max_steps # time held for

    for handle in handles:
        perturb_x[handle_to_row[handle], 2] = t/max_steps # time perturbed at

    data["agent"].x = torch.concat([x, perturb_x], dim=1) # add additional features to agent

    # store outcomes for each agent
    y = torch.zeros((x.shape[0], 4), dtype=torch.float)
    for handle in handles: 
        val = res[handle]
        arrived = True if val["arrival_time"] is not None else False # arrived?
        on_time = val["on_time"] # on time?
        time = val["arrival_time"] - t if arrived else torch.nan # time from cur timestep until arrived
        # delay compared to baseline
        delay = val["arrival_time"] - baseline[handle]["arrival_time"] if arrived and baseline[handle]["arrival_time"] is not None else torch.nan
        y[handle_to_row[handle], ARRIVED] = arrived
        y[handle_to_row[handle], ON_TIME] = on_time
        y[handle_to_row[handle], TIME] = time
        y[handle_to_row[handle], DELAY] = delay

    data["agent"].y = y # add outcome attribute
    # hold_train --> handle of held train, perturb_t --> how long held for?
    hold_train, perturb_t = next(iter(holds.items())) if holds else (-1, 0) 
    # store data generation attributes
    data.seed, data.t, data.hold_handle, data.hold_t = torch.tensor([seed]), torch.tensor([t]), torch.tensor([hold_train]), torch.tensor([perturb_t]), 
    return data

### functionality for saving everything ###

def processed_path(out_dir, policy_name, formulation, seed):
    """
    out_dir: directory to save everything to (string)
    policy_name: "shortest_path" or "deadlock_avoidance_heuristic"
    formulation: see formulations
    seed: seed used to generate environment layout
    """
    path = os.path.join(out_dir, policy_name, formulation, f"layout_{seed:05d}.pt")
    return path

def save_graphs(graphs, path):
    """
    saves list of HeteroData graphs
    graphs: list of HeteroData graphs
    path: processed_path output 
    """
    # save to temp file before moving to path 
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(graphs, tmp)
    os.replace(tmp, path)

def proccess_seed(seed, policy_name, formulations, raw_dir, out_dir, near_cnt, heading=False):
    """processes graphs for environment seed
    policy_name: "shortest_path" or "deadlock_avoidance_heuristic"
    formulations: list of formulation strings
    raw_dir: path name to directory containing all pickled data
    near_cnt: number of "near" edges to add along shortest path
    heading: including features (leave False)
    Returns: dict keyed "seed" "status confirming correct output generated
    """
    # find which formulations still need to be proccessed into PyG
    to_proccess = []
    for formulation in formulations: # iterate through all formulations
        # don't reprocess graphs that already exist
        if not os.path.exists(processed_path(out_dir, policy_name, formulation, seed)):
            to_proccess.append(formulation)
    if not to_proccess:
        # status 
        return {"seed": seed, "status": "already_exists"}
    
    # gets the raw_path directory based on policy_name and seed 
    raw_path = get_path(raw_dir, policy_name, seed)
    if not os.path.exists(raw_path):
        return {"seed": seed, "status": "missing"}
    
    try:
        raw = load_result(raw_path) # load in pickled file as dict
        # stores all graphs for a formulation (a seed generates multiple graphs)
        formulations_map = {formulation: [] for formulation in to_proccess}
        # baseline is always first snapshot; baseline keyed arrival_time, on_time
        baseline = raw["snapshots"][0]["perturbed"][0]["res"]
        # only one track layout per seed
        track_graphs = snap_to_tracks_nx(raw)
        max_steps = raw["max_steps"]
        # for each graph snap convert to formulations
        for snap in raw["snapshots"]:
            t = snap["t"]
            # get trains graph 
            train_graphs = snap_to_trains_nx(track_graphs, snap, raw, near_cnt, heading)
            for formulation in to_proccess:
                # convert to PyG
                base_data = snap_to_trains_pyg(train_graphs, formulation)
                if base_data is not None:
                    # add baseline graph (empty holds dict)
                    formulations_map[formulation].append(make_pyg_graph(base_data, {}, baseline, baseline, t, max_steps, seed))
                    # add graph snap for each perturbation
                    for perturbed in snap["perturbed"]:
                        holds = perturbed["hold"]
                        if not holds:
                            continue
                        res = perturbed["res"]
                        data = make_pyg_graph(base_data, holds, res, baseline, t, max_steps, seed)
                        formulations_map[formulation].append(data)
        # save list graphs to processed path, the first is always the baseline 
        for formulation, graphs in formulations_map.items():
            path = processed_path(out_dir, policy_name, formulation, seed)
            save_graphs(graphs, path)
        return {"seed": seed, "status": "saved"}
    except Exception: # couldn't convert 
        return {"seed": seed, "status": "error"}
    
def proccess_batch(seeds, policy_name, formulations, raw_dir, out_dir, near_cnt, heading=False):
    """Processes a batch of inputs from pickled dicts to PyG HeteroData
    seeds: list of seeds
    policy_name: "shortest_path" or "deadlock_avoidance_heuristic"
    formulations: list of formulation strings to process (see FORMULATIONS)
    raw_dir: top level directory path name containing all raw pickled data
    out_dir: top level out directory path name 
    near_cnt: number of near edges to add to PyG graph 
    heading: bool add heading features (True reduces inductive capacity of model)
    """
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
    parser.add_argument("--policy", default="shortest_path") # policy name
    parser.add_argument("--seeds", nargs=2, type=int, required=True) # range of seeds 
    parser.add_argument("--raw", default="data/raw") # raw directory for one layout, e.g. data/raw/30x30_5
    parser.add_argument("--out", default="data/processed") # out directory (we recommend defering to defaults)
    parser.add_argument("--formulations", nargs="+", default=FORMULATIONS, choices=FORMULATIONS) # formulations to use
    parser.add_argument("--near-cnt", type=int, default=3) # near_cnt edges to add
    parser.add_argument("--heading", action="store_true") # include heading?
    args = parser.parse_args()

    proccess_batch(range(*args.seeds), args.policy, args.formulations, args.raw, args.out, args.near_cnt, args.heading)


    












