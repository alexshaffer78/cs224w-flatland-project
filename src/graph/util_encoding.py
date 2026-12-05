from flatland.utils.rendertools import RenderTool
from flatland.envs.graph.graph_rendering import add_flatland_styling
from flatland.envs.agent_utils import EnvAgent

from collections import defaultdict

import matplotlib.pyplot as plt
import networkx as nx

from .rail_encoding import DIRS

EDGE_COLORS = {
    "move": "gray",
    "same_cell": "pink",
    "occupies": "black",
    "src": "green",
    "dst": "red",
    "near": "purple",
    "next": "orange",
}

def get_agents(agents: list[EnvAgent]):
    """Saves a list of EnvAgents from environment as a list of dictionaries so they can be accessed once
    an environment instance has closed."""
    res = []
    for agent in agents:
        map = {}
        map["state"] = int(agent.state)
        map["handle"] = agent.handle 
        map["current_configuration"] = _convert_config(agent.current_configuration)
        map["initial_configuration"] = _convert_config(agent.initial_configuration)
        map["target"] = _convert_config(next(iter(agent.targets)))
        map["speed"] = float(agent.speed_counter.speed)
        map["malfunction_down_counter"] = int(agent.malfunction_handler.malfunction_down_counter)
        map["earliest_departure"] = int(agent.earliest_departure)
        map["latest_arrival"] = int(agent.latest_arrival)
        map["max_speed"] = float(agent.speed_counter.max_speed)
        res.append(map)
    return res 

def _convert_config(config):
    if not config:
        return None
    (r, c), h = config
    return ((int(r), int(c)), int(h))

def render(env, renderer=None, figsize=(10, 10)):
    if renderer is None:
        renderer = RenderTool(env, gl="PILSVG")
    renderer.render_env(show=False, show_observations=False, show_predictions=False)
    img = renderer.get_image()
    plt.figure(figsize=figsize)
    plt.imshow(img)
    plt.axis("off")
    plt.show()
    return img

### Helpers Get Positions for Plotting for rail_encoding.py ###

def get_positions_lossless(lossless_digraph_G: nx.DiGraph, delta=0.2):
    """Plotting function for lossless digraph"""
    pos = {}
    for (r, c, h) in lossless_digraph_G.nodes:
        dr, dc = DIRS[h]
        pos[(r, c, h)] = (c + delta * dc, r + delta * dr)

    return pos

def get_condensed_directed_positions(condensed_digraph_G: nx.DiGraph, delta=0.2):
    """Plotting function for condensed digraph."""
    pos = {}
    for node, d in condensed_digraph_G.nodes(data=True):
        if d["junction"]:
            r, c, h = node
        else:
            r, c, h = d["end"]
        dr, dc = DIRS[h]
        pos[node] = (c + delta * dc, r + delta * dr)

    return pos

def get_positions_undirected(undirected_G: nx.Graph):
    """Plotting function for undirected graph."""
    pos = {}
    for r, c in undirected_G.nodes:
        pos[(r, c)] = (c, r)

    return pos

def get_condensed_undirected_positions(condensed_undirected_G: nx.Graph):
    pos = {}
    for node, d in condensed_undirected_G.nodes(data=True):
        if d["junction"]:
            r, c = node
        else:
            r, c = next(iter(d["end_points"]))
        pos[node] = (c, r)
    return pos

def render_rail_graph(graph: nx.Graph, pos, figsize=(20, 20), node_size=12, arrowsize=8, width=0.8, env=None):
    _, ax = plt.subplots(figsize=figsize)
    nx.draw_networkx(
        graph,
        pos=pos,
        ax=ax,
        node_size=node_size,
        with_labels=False,
        arrows=True,
        arrowsize=arrowsize,
        width=width,
        node_color="red"
    )
    if env:
        add_flatland_styling(env, ax)
    else:
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.axis("off")

### Helpers for Plotting for train_encoding.py ###

def get_plot_feats_lossless(G: nx.DiGraph, delta=0.2, agent_offset=0.4):
    """Positions, colors and sizes for a lossless graph with trains attached."""
    pos, color, size = {}, {}, {}
    cmap = plt.get_cmap("tab10")
    for node, d in G.nodes(data=True):
        if d["ntype"] == "agent":
            pid = node[1]
            r, c = d["cell"]
            jitter = 0.15 * (pid % 3)
            pos[node] = (c - agent_offset + jitter, r - agent_offset)
            color[node] = cmap(pid % 10)
            size[node] = 140
        else:
            r, c, h = node
            dr, dc = DIRS[h]
            pos[node] = (c + delta * dc, r + delta * dr)
            if d["occupied"]:
                color[node], size[node] = "orange", 50
            elif d["junction"]:
                color[node], size[node] = "blue", 25
            else:
                color[node], size[node] = "red", 12
    return pos, color, size

def get_plot_feats_condensed_digraph(G: nx.MultiDiGraph, delta=0.2, agent_offset=0.4):
    """Positions, colors and sizes for a condensed digraph with trains attached."""
    pos, color, size = {}, {}, {}
    cmap = plt.get_cmap("tab10")
    for node, d in G.nodes(data=True):
        if d["ntype"] == "agent":
            pid = node[1]
            r, c = d["cell"]
            jitter = 0.15 * (pid % 3)
            pos[node] = (c - agent_offset + jitter, r - agent_offset)
            color[node] = cmap(pid % 10)
            size[node] = 140
        else:
            r, c, h = d["end"]
            dr, dc = DIRS[h]
            pos[node] = (c + delta * dc, r + delta * dr)
            if d["occupied"]:
                color[node], size[node] = "orange", 50
            elif d["junction"]:
                color[node], size[node] = "blue", 25
            else:
                color[node], size[node] = "red", 12
    return pos, color, size

def get_plot_feats_undirected(G: nx.MultiDiGraph, agent_offset=0.4):
    """Positions, colors and sizes for an undirected cell graph with trains attached."""
    pos, color, size = {}, {}, {}
    cmap = plt.get_cmap("tab10")
    for node, d in G.nodes(data=True):
        if d["ntype"] == "agent":
            pid = node[1]
            r, c = d["cell"]
            jitter = 0.15 * (pid % 3)
            pos[node] = (c - agent_offset + jitter, r - agent_offset)
            color[node] = cmap(pid % 10)
            size[node] = 140
        else:
            r, c = node
            pos[node] = (c, r)
            if d["occupied"]:
                color[node], size[node] = "orange", 50
            elif d["junction"]:
                color[node], size[node] = "blue", 25
            else:
                color[node], size[node] = "red", 12
    return pos, color, size

def get_plot_feats_condensed_undirected(G: nx.MultiDiGraph, agent_offset=0.4):
    """Positions, colors and sizes for a condensed undirected graph with trains attached."""
    pos, color, size = {}, {}, {}
    cmap = plt.get_cmap("tab10")
    for node, d in G.nodes(data=True):
        if d["ntype"] == "agent":
            pid = node[1]
            r, c = d["cell"]
            jitter = 0.15 * (pid % 3)
            pos[node] = (c - agent_offset + jitter, r - agent_offset)
            color[node] = cmap(pid % 10)
            size[node] = 140
        else:
            if d["junction"]:
                r, c = node
            else:
                r, c = next(iter(d["end_points"]))
            pos[node] = (c, r)
            if d["occupied"]:
                color[node], size[node] = "orange", 50
            elif d["junction"]:
                color[node], size[node] = "blue", 25
            else:
                color[node], size[node] = "red", 12
    return pos, color, size

def render_train_graph(graph, pos, color, size, figsize=(30, 30), arrowsize=8, width=0.8, env=None):
    _, ax = plt.subplots(figsize=figsize)
    nodes = list(graph.nodes)
    nx.draw_networkx_nodes(
        graph, 
        pos, 
        nodelist=nodes,
        ax=ax,
        node_color=[color[n] for n in nodes],
        node_size=[size[n] for n in nodes]
    )

    edge_type = defaultdict(list)
    for u, v, d in graph.edges(data=True):
        edge_type[d["etype"]].append((u, v))

    for etype, edges in edge_type.items():
        nx.draw_networkx_edges(
            graph, 
            pos, 
            edgelist=edges, 
            ax=ax, 
            width=width, 
            arrowsize=arrowsize,
            edge_color=EDGE_COLORS.get(etype, "black")
        )
        ax.plot([], [], color=EDGE_COLORS.get(etype, "black"), lw=2, label=etype)
    ax.legend(loc="upper right", fontsize=10)

    if env:
        add_flatland_styling(env, ax)
    else:
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.axis("off")
    return ax