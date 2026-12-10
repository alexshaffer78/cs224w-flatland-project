import torch 
from torch_geometric.data import HeteroData
import networkx as nx
from math import log  
from collections import defaultdict

CTYPES = {"simple": 0, 
        "dead_end": 1, 
        "simple_switch": 2, 
        "y_switch": 3, 
        "diamond": 4, 
        "single_slip": 5, 
        "double_slip": 6}

# formulations 1 and 2
DIRECTED_RELS = [
    ("agent", "occupies", "track"),
    ("track", "occupies", "agent"),
    ("agent", "dst", "track"),
    ("track", "dst", "agent"), 
    ("agent", "src", "track"),
    ("track", "src", "agent"),
    
    # next k cells along shortest path route
    ("track", "near", "agent"),
    ("agent", "near", "track"),
    
    ("track", "move", "track"),
    ("track", "same_cell", "track"),

    # opposite direction of travel
    ("track", "rev_move", "track")
]

# formulations 3 and 4
UNDIRECTED_RELS = [
    ("agent", "occupies", "track"),
    ("track", "occupies", "agent"),
    ("agent", "dst", "track"),
    ("track", "dst", "agent"), 
    ("agent", "src", "track"),
    ("track", "src", "agent"),
    ("track", "near", "agent"),
    ("agent", "near", "track"),

    # next immediate cell given current heading
    ("agent", "next", "track"), 
    ("track", "next", "agent"), 

    ("track", "move", "track")
]

def get_ctype(ctype):
    res = [0] * len(CTYPES)
    res[CTYPES[ctype]] = 1
    return res 

def track_feat_lossless(attr):
    """Function to extract track features for the directed lossless formulation (formulation #1).
    attr: attributes of track node"""
    ctype = get_ctype(attr["ctype"])
    junction = int(attr["junction"])
    occupied = int(attr["occupied"])
    return ctype + [junction, occupied, 0]

def track_feat_condensed_digraph(attr):
    """Function to extract track features for the directed condensed formulation (formulation #2).
    attr: attributes of track node"""
    ctype = get_ctype(attr["ctype"])
    junction = int(attr["junction"])
    occupied = attr["occupied"]
    length = log(attr["length"])

    return ctype + [junction, occupied, length]

def track_feat_undirected(attr):
    """Function to extract track features for the undirected formulation (formulation #3).
    attr: attributes of track node"""
    ctype = get_ctype(attr["ctype"])
    junction = int(attr["junction"])
    occupied = attr["occupied"]
    res = ctype + [junction, occupied, 0] 
    return res

def track_feat_undirected_condensed(attr):
    """Function to extract track features for the undirected condensed formulation (formulation #4).
    attr: attributes of track node
    """
    ctype = get_ctype(attr["ctype"])
    junction = int(attr["junction"])
    occupied = attr["occupied"]
    length = log(attr["length"])
    res = ctype + [junction, occupied, length] 
    return res

def convert_to_pyg(G: nx.DiGraph, track_feat_fn, directed):
    """This function takes in train_graph graph and converts it to a PyG graph for graph learning.
    It takes in the graph, a track_feat_fn which extracts track features for the particular graph
    formulation, and bool directed (true for formulation #1, formulation #2, false for others)
    which controls which relations are used in the final representation. 
    G: one of the four track graph formulations attributes from a TrackGraphs() object
    track_feat_fn: function to extract node features give the formulation used 
    directed: bool determining which relations to use
    return: PyG heterograph object
    """
    rels = DIRECTED_RELS if directed else UNDIRECTED_RELS
    agents, tracks = [], []

    # divide nodes into agent nodes and track nodes 
    for node, attr in G.nodes(data=True):
        if attr["ntype"] == "agent":
            agents.append(node)
        else:
            tracks.append(node)
    
    agent_map = {node: i for i, node in enumerate(agents)}
    track_map = {node: i for i, node in enumerate(tracks)}
    
    # partition edges into relation buckets 
    rels_map = defaultdict(set)
    for u, v, attr in G.edges(data=True):
        u_ntype = G.nodes[u]["ntype"]
        v_ntype = G.nodes[v]["ntype"]
        u_i = agent_map[u] if u_ntype == "agent" else track_map[u]
        v_i = agent_map[v] if v_ntype == "agent" else track_map[v]
        rels_map[(u_ntype, attr["etype"], v_ntype)].add((u_i, v_i))

    # track entrances and exits as node features 
    entr = [0] * len(tracks)
    exit = [0] * len(tracks)
    for i, j in rels_map[("track", "move", "track")]:
        exit[i] += 1
        entr[j] += 1
    
    # in directed graph we add another relation type "("track", "rev_move", "track")" to propagate info backwards
    if directed:
        for i, j in rels_map[("track", "move", "track")]:
            rels_map[("track", "rev_move", "track")].add((j, i))

    data = HeteroData()
    data["agent"].x = torch.tensor([G.nodes[agent]["features"] for agent in agents], dtype=torch.float) # agent features
    data["agent"].handle = torch.tensor([agent[1] for agent in agents], dtype=torch.long) # agent handles (from underlying env)
    # track features (do not contain any positional or heading information that would hinder inductive framing)
    data["track"].x = torch.tensor([track_feat_fn(G.nodes[track]) + [exit[i], entr[i]] for i, track in enumerate(tracks)], dtype=torch.float)

    # add edges of each relation type
    for rel in rels:
        edges = rels_map[rel]
        if edges:
            data[rel].edge_index = torch.tensor(sorted(edges), dtype=torch.long).T.contiguous()
        else: 
            data[rel].edge_index = torch.empty((2, 0), dtype=torch.long)

    return data










