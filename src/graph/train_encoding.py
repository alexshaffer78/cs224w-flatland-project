import numpy as np
import networkx as nx
from flatland.envs.step_utils.states import TrainState
from collections import defaultdict

from .rail_encoding import TrackGraphs, DIRS

class TrainGraphs:
    def __init__(self, track_graphs: TrackGraphs, agents, dist, time, max_steps, near_cnt, heading=False):
        """TrainGraphs takes in the track_graphs, a list of agent dicts with features extracted from env using 
        util_encodings get_agents, dist numpy array from flatland, time in env, max_step in env, the near_cnt 
        cutoff for the max number of near edges, and heading bool to determine where or not heading is included
        as a feature.
        track_graphs: TrackGraphs() class
        agents: agent dict with features extracted from environment (call src/data/util.py get_agents())
        dist: env.rail.dist
        time: time step in environment
        max_steps: max environment steps
        near_cnt: number of edges from agent to track nodes in shortest path direction to destination
        heading: whether or not to include 16 bit heading feature (not inductive if included)
        """
        self.near_cnt = near_cnt
        self.agents = agents
        self.dist = dist 
        self.time = time
        self.max_steps = max_steps
        self.heading=heading

        self.features, self.agents_cur, self.agents_src, self.agents_dst, self.on_map, self.malfs = self.get_agent_features()
        self.routes = self.get_routes(track_graphs.lossless_digraph_G)
        self.nxt = self.get_next(track_graphs.lossless_digraph_G)
        self.nxt_condensed = self.get_next_condensed(track_graphs.condensed_digraph_G, track_graphs.seg_map_dir, track_graphs.seg_map_undir)

        # graph formulations as attributes
        self.lossless_trains_digraph_G = self.attach_trains_lossless_digraph(track_graphs.lossless_digraph_G, track_graphs.cell_nodes)
        self.condensed_trains_digraph_G = self.attach_trains_condensed_digraph(track_graphs.condensed_digraph_G, track_graphs.seg_map_dir, track_graphs.seg_offset, track_graphs.cell_nodes)
        self.undirected_trains_graph_G = self.attach_trains_undirected(track_graphs.undirected_G)
        self.undirected_condensed_trains_graph_G = self.attach_trains_condensed_undirected(track_graphs.condensed_undirected_G, track_graphs.seg_map_undir, track_graphs.seg_offset, track_graphs.cell_nodes)

    ### Functions to extract final graph representations ###

    def attach_trains_lossless_digraph(self, lossless_G: nx.DiGraph, cell_nodes: dict):
        """Lossless digraph with trains, adds in agent node to track graph. 
        lossless_G: lossless_G track graph.
        cell_nodes: cell_nodes from lossless_G track graph."""
        G = lossless_G.copy()
        nx.set_node_attributes(G, False, name='occupied')
        for agent in self.agents:
            # agent has reach the station
            if agent["state"] == TrainState.DONE:
                continue 
            pid = agent["handle"]
            r_cur, c_cur, h_cur = self.agents_cur[pid]
            r_src, c_src, h_src = self.agents_src[pid]
            r_dst, c_dst = self.agents_dst[pid]

            # turn track node occupied by train to occupied 
            if self.on_map[pid]:
                for (r, c, h) in cell_nodes[(r_cur, c_cur)]:
                    G.nodes[(r, c, h)]["occupied"] = True

            # add agent features from environment 
            G.add_node(("agent", pid), ntype="agent", cell=(r_cur, c_cur), heading=h_cur, features=self.features[pid])

            # occupies edge
            if self.on_map[pid]:
                G.add_edge((r_cur, c_cur, h_cur), ("agent", pid), etype="occupies")
                G.add_edge(("agent", pid), (r_cur, c_cur, h_cur), etype="occupies")
            else:
                G.add_edge((r_src, c_src, h_src), ("agent", pid), etype="src")
                G.add_edge(("agent", pid), (r_src, c_src, h_src), etype="src")

            # destination edge
            for h in DIRS.keys():
                if (r_dst, c_dst, h) in G.nodes:
                    G.add_edge(("agent", pid), (r_dst, c_dst, h), etype="dst")
                    G.add_edge((r_dst, c_dst, h), ("agent", pid), etype="dst")

            i = 0
            # add self.near_cnt edges along shortest path 
            for node in self.routes[pid]:
                if i >= self.near_cnt:
                    break 
                G.add_edge(("agent", pid), node, etype="near")
                G.add_edge(node, ("agent", pid), etype="near")
                i += 1

        return G
    
    def attach_trains_condensed_digraph(self, condensed_G: nx.DiGraph, seg_map: dict, seg_offset: dict, cell_nodes: dict):
        """Condensed lossless formulation with trains added back in.
        condensed_G: condensed_G digraph track graph
        seg_map: condensed_G digraph segmap
        seg_offset: track graph seg_offset
        cell_nodes: call_nodes from track_graphs class
        """
        G = nx.MultiDiGraph(condensed_G)
        nx.set_node_attributes(G, 0, name="occupied")
        for agent in self.agents:
            # reach station
            if agent["state"] == TrainState.DONE:
                continue 
            pid = agent["handle"]
            r_cur, c_cur, h_cur = self.agents_cur[pid]
            cur = seg_map[self.agents_cur[pid]]
            src = seg_map[self.agents_src[pid]]
            r_dst, c_dst = self.agents_dst[pid]

            # set occupied in occupied track node
            if self.on_map[pid]:
                segs = {seg_map[node] for node in cell_nodes[(r_cur, c_cur)]}
                for seg in segs:
                    G.nodes[seg]["occupied"] += 1/condensed_G.nodes[seg]["length"]

            # calculate distance from end of track node (condensed so they have length)
            offset = condensed_G.nodes[cur]["length"] - 1 - seg_offset[(r_cur, c_cur, h_cur)]
            offset /= agent["max_speed"] # time steps to end of segment
            offset /= self.max_steps # normalize

            # agent node with features 
            G.add_node(("agent", pid), ntype="agent", cell=(r_cur, c_cur), heading=h_cur, features=self.features[pid] + [offset])
            if self.on_map[pid]:
                G.add_edge(cur, ("agent", pid), etype="occupies")
                G.add_edge(("agent", pid), cur, etype="occupies")
            else:
                G.add_edge(src, ("agent", pid), etype="src")
                G.add_edge(("agent", pid), src, etype="src")

            dsts = {seg_map[node] for node in cell_nodes[(r_dst, c_dst)]}
            for dst in dsts:
                G.add_edge(("agent", pid), dst, etype="dst")
                G.add_edge(dst, ("agent", pid), etype="dst")

            # near edges to condensed components -- reach further than in lossless
            i, prev = 0, (r_cur, c_cur, h_cur)
            for node in self.routes[pid]:
                if i >= self.near_cnt:
                    break 
                if seg_map[node]!=seg_map[prev]:
                    G.add_edge(("agent", pid), seg_map[node], etype="near")
                    G.add_edge(seg_map[node], ("agent", pid), etype="near")
                    prev = node 
                    i += 1
        return G
    
    def attach_trains_undirected(self, undirected_G: nx.Graph):
        """Undirected lossless formulation.
        undirected_G: undirected_G from tracks graph.
        """

        G = nx.MultiDiGraph(undirected_G)
        nx.set_node_attributes(G, False, name='occupied')
        for agent in self.agents:
            # agent has reach the station
            if agent["state"] == TrainState.DONE:
                continue 
            pid = agent["handle"]
            
            # get absolute positions and headings of tracks to update track nodes
            r_cur, c_cur, h_cur = self.agents_cur[pid]
            r_src, c_src, _ = self.agents_src[pid]
            r_dst, c_dst = self.agents_dst[pid]

            # track occupied 
            if self.on_map[pid]:
                G.nodes[(r_cur, c_cur)]["occupied"] = True

            # add node of type agent with extracted features 
            G.add_node(("agent", pid), ntype="agent", cell=(r_cur, c_cur), heading=h_cur, features=self.features[pid])
            
            # add occupies, src, and dst edges
            if self.on_map[pid]:
                G.add_edge((r_cur, c_cur), ("agent", pid), etype="occupies")
                G.add_edge(("agent", pid), (r_cur, c_cur), etype="occupies")
            else:
                G.add_edge((r_src, c_src), ("agent", pid), etype="src")
                G.add_edge(("agent", pid), (r_src, c_src), etype="src")

            G.add_edge(("agent", pid), (r_dst, c_dst), etype="dst")
            G.add_edge((r_dst, c_dst), ("agent", pid), etype="dst")

            # set because may be duplicates coming from directed formulation
            seen = {(r_cur, c_cur)}
            for r, c, _ in self.routes[pid]:
                if len(seen) > self.near_cnt:
                    break 
                seen.add((r, c))
            seen.remove((r_cur, c_cur))

            # shortest path to dest next self.near_count nodes
            for node in seen:
                G.add_edge(("agent", pid), node, etype="near")
                G.add_edge(node, ("agent", pid), etype="near")
            
            # edge in next tracks legal to move to 
            for r, c in self.nxt[pid]:
                G.add_edge(("agent", pid), (r, c), etype="next")
                G.add_edge((r, c), ("agent", pid), etype="next")
        return G
    

    def attach_trains_condensed_undirected(self, condensed_G: nx.Graph, seg_map: dict, seg_offset: dict, cell_nodes: dict):
        """Undirected condensed formulation. 
        condensed_G: condensed_G undirected track graph
        seg_map: condensed_G undirected segmap
        seg_offset: track graph seg_offset undirected
        cell_nodes: call_nodes from track_graphs class
        """
        G = nx.MultiDiGraph(condensed_G)
        nx.set_node_attributes(G, 0, name="occupied")
        for agent in self.agents:
            # reached station
            if agent["state"] == TrainState.DONE:
                continue 
            pid = agent["handle"]

            r_cur, c_cur, h_cur = self.agents_cur[pid] # agent absolute features
            r_src, c_src, _ = self.agents_src[pid]
            cur = seg_map[(r_cur, c_cur)] # find what undirected track node agent on
            src = seg_map[(r_src, c_src)]
            dst = seg_map[self.agents_dst[pid]]

            # occupied edges 
            if self.on_map[pid]:
                segs = {seg_map[(r, c)] for r, c, _ in cell_nodes[(r_cur, c_cur)]}
                for seg in segs:
                    G.nodes[seg]["occupied"] += 1/condensed_G.nodes[seg]["length"]

            # calculate how far from being off the end of this segment 
            offset = condensed_G.nodes[cur]["length"] - 1 - seg_offset[(r_cur, c_cur, h_cur)]
            offset /= agent["max_speed"]
            offset /= self.max_steps

            G.add_node(("agent", pid), ntype="agent", cell=(r_cur, c_cur), heading=h_cur, features=self.features[pid] + [offset])
            # occupies and src edges (bidirectional)
            if self.on_map[pid]:
                G.add_edge(cur, ("agent", pid), etype="occupies")
                G.add_edge(("agent", pid), cur, etype="occupies")
            else:
                G.add_edge(src, ("agent", pid), etype="src")
                G.add_edge(("agent", pid), src, etype="src")

            # agent to destination edges
            G.add_edge(("agent", pid), dst, etype="dst")
            G.add_edge(dst, ("agent", pid), etype="dst")

            # get near edges 
            seen = {cur}
            for r, c, _ in self.routes[pid]:
                if len(seen) > self.near_cnt:
                    break 
                seen.add(seg_map[(r, c)])
            seen.remove(cur)

            # shortest path self.near_cnt next track segments
            for node in seen:
                G.add_edge(("agent", pid), node, etype="near")
                G.add_edge(node, ("agent", pid), etype="near")

            # edge in next tracks legal to move to 
            for node in self.nxt_condensed[pid]:
                G.add_edge(("agent", pid), node, etype="next")
                G.add_edge(node, ("agent", pid), etype="next")

        return G
    

    def get_agent_features(self):
        """Computes feature dicts, positions, map status, and malfunction status for each agent."""
        features, agents_cur, agents_src, agents_dst, on_map, malfs = {}, {}, {}, {}, {}, {}

        # loops through each train agent and extract agent features adding them to the graph
        for agent in self.agents:
            if agent["state"] == TrainState.DONE:
                continue 
            pid = agent["handle"]
            on = agent["current_configuration"] is not None
            (r_src, c_src), h_src = agent["initial_configuration"]
            r_cur, c_cur, h_cur = r_src, c_src, h_src
            if on:
                (r_cur, c_cur), h_cur = agent["current_configuration"]
            remaining = self.dist[pid, r_cur, c_cur, h_cur]
            unreachable = False
            if not np.isfinite(remaining):
                remaining = self.max_steps - self.time + 1
                unreachable = True

            (r_dst, c_dst), _ = agent["target"]
            
            # malfunctions, remaining distance speed, schedule slack --> feature vector
            state = [int(agent["state"] == s) for s in TrainState]
            head = [int(h_cur==i) for i in range(4)]
            speed = float(agent["speed"])
            malf = agent["malfunction_down_counter"]
            dprt = max(agent["earliest_departure"] - self.time, 0)
            slack = (agent["latest_arrival"] - max(self.time, agent["earliest_departure"]) - remaining / agent["max_speed"])
            malf /= self.max_steps
            dprt /= self.max_steps
            slack /= self.max_steps
            remaining /= self.max_steps
            feature = head if self.heading else []
            feature += state + [float(on), float(unreachable), remaining, speed, malf, dprt, slack]

            # dicts of agent pid to features, positions, src, dest, on_map, and malfunction timer
            features[pid] = feature
            agents_cur[pid] = (r_cur, c_cur, h_cur)
            agents_src[pid] = (r_src, c_src, h_src)
            agents_dst[pid] = (r_dst, c_dst)
            on_map[pid] = on
            malfs[pid] = malf > 0 
        
        return features, agents_cur, agents_src, agents_dst, on_map, malfs
    
    def get_routes(self, lossless_G: nx.DiGraph, max_len=None):
        """Creates dict of shortest paths of length max_len for all agents. 
        lossless_G: lossless_G track_graph
        max_len: max number number of edges to add starting from agent 
        """
        if not max_len: max_len = self.max_steps
        routes = {}
        for agent in self.agents:
            pid = agent["handle"]
            if agent["state"] == TrainState.DONE:
                continue 
            # shortest path
            routes[pid] = self._shortest_path(lossless_G, self.agents_cur[pid], pid, max_len)
        return routes 

    def _shortest_path(self, lossless_G: nx.DiGraph, state, pid, max_len=None):
        """Finds the nodes along the shortest path using lossless_G from TrackGraphs class.
        lossless_G: lossless_G digraph from track_graphs
        state: (r, c, h) tuple 
        pid: agent handle
        max_len: max_len of shortest path starting from agent
        """
        if not max_len: max_len = self.max_steps

        dist_i = self.dist[pid]
        d, route, i = dist_i[state], [], 0
        # if np.isfinite(d) means unreachable
        while np.isfinite(d) and d > 0 and i <= max_len:
            route.append(state)
            next_state = None
            # iterate through all succeeding nodes in directed track graph
            for v in lossless_G.successors(state):
                # shortest path should reduce distance by 1
                if lossless_G.edges[(state, v)]["etype"] == "move" and dist_i[v] == d-1:
                    next_state = v
                    break
            if not next_state:
                break 
            state = next_state
            d, i = d - 1, i + 1

        return route[1:]
    
    def get_next(self, lossless_G: nx.DiGraph):
        """lossless_G: directed lossless track graph
        gets the next edges i.e. the edges it is possible to move to from current position. Used for
        undirected formulation.
        Returns: next for lossless undirected (formulation #3)
        """
        nxt = defaultdict(set)
        for agent in self.agents:
            if agent["state"] == TrainState.DONE:
                continue
            pid = agent["handle"]
            state = self.agents_cur[pid]
            # all nodes possible to traverse to next should be in successors
            for v in lossless_G.successors(state):
                if lossless_G.edges[(state, v)]["etype"] == "move":
                    r, c, _ = v
                    nxt[pid].add((r, c))
        return nxt
    
    def get_next_condensed(self, condensed_G: nx.DiGraph, seg_map_dir, seg_map_undir):
        """
        condensed_G: directed condensed graph from TrackGraphs() 
        seg_map_dir: directed segmap from TrackGraphs() 
        seg_map_undir: undirected segmap from TrackGraphs()
        Returns: next edges for an agent in the condensed undirected graph.
        """
        nxt = defaultdict(set)
        for agent in self.agents:
            if agent["state"] == TrainState.DONE:
                continue
            pid = agent["handle"]
            state = seg_map_dir[self.agents_cur[pid]]
            # used successors in the condensed lossless graph to find valid movement directions in the undirected verion
            for v in condensed_G.successors(state):
                if condensed_G.edges[(state, v)]["etype"] == "move":
                    r, c, _ = condensed_G.nodes[v]["start"]
                    nxt[pid].add(seg_map_undir[(r,c)])
        return nxt









