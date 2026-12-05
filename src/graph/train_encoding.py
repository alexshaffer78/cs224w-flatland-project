import numpy as np
import networkx as nx
from flatland.envs.step_utils.states import TrainState
from collections import defaultdict

from .rail_encoding import TrackGraphs, DIRS

class TrainGraphs:
    def __init__(self, track_graphs: TrackGraphs, agents, dist, time, max_steps, near_cnt, heading=False, norm=False):
        """TrainGraphs takes in the track_graphs, a list of agent dicts with features extracted from env using 
        util_encodings get_agents, dist numpy array from flatland, time in env, max_step in env, the near_cnt 
        cutoff for the max number of near edges, and heading bool to determine where or not heading is included
        as a feature."""
        self.near_cnt = near_cnt
        self.agents = agents
        self.dist = dist 
        self.time = time
        self.max_steps = max_steps
        self.heading=heading
        self.norm = norm

        self.features, self.agents_cur, self.agents_src, self.agents_dst, self.on_map, self.malfs = self.get_agent_features()
        self.routes = self.get_routes(track_graphs.lossless_digraph_G)
        self.nxt = self.get_next(track_graphs.lossless_digraph_G)
        self.nxt_condensed = self.get_next_condensed(track_graphs.condensed_digraph_G, track_graphs.seg_map_dir, track_graphs.seg_map_undir)

        self.lossless_trains_digraph_G = self.attach_trains_lossless_digraph(track_graphs.lossless_digraph_G, track_graphs.cell_nodes)
        self.condensed_trains_digraph_G = self.attach_trains_condensed_digraph(track_graphs.condensed_digraph_G, track_graphs.seg_map_dir, track_graphs.seg_offset, track_graphs.cell_nodes)
        self.undirected_trains_graph_G = self.attach_trains_undirected(track_graphs.undirected_G)
        self.undirected_condensed_trains_graph_G = self.attach_trains_condensed_undirected(track_graphs.condensed_undirected_G, track_graphs.seg_map_undir, track_graphs.seg_offset, track_graphs.cell_nodes)

    ### Functions to extract final graph representations ###

    def attach_trains_lossless_digraph(self, lossless_G: nx.DiGraph, cell_nodes: dict):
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

            if self.on_map[pid]:
                for (r, c, h) in cell_nodes[(r_cur, c_cur)]:
                    G.nodes[(r, c, h)]["occupied"] = True

            G.add_node(("agent", pid), ntype="agent", cell=(r_cur, c_cur), heading=h_cur, features=self.features[pid])
            if self.on_map[pid]:
                G.add_edge((r_cur, c_cur, h_cur), ("agent", pid), etype="occupies")
                G.add_edge(("agent", pid), (r_cur, c_cur, h_cur), etype="occupies")
            else:
                G.add_edge((r_src, c_src, h_src), ("agent", pid), etype="src")
                G.add_edge(("agent", pid), (r_src, c_src, h_src), etype="src")

            for h in DIRS.keys():
                if (r_dst, c_dst, h) in G.nodes:
                    G.add_edge(("agent", pid), (r_dst, c_dst, h), etype="dst")
                    G.add_edge((r_dst, c_dst, h), ("agent", pid), etype="dst")

            i = 0
            for node in self.routes[pid]:
                if i >= self.near_cnt:
                    break 
                G.add_edge(("agent", pid), node, etype="near")
                G.add_edge(node, ("agent", pid), etype="near")
                i += 1

        return G
    
    def attach_trains_condensed_digraph(self, condensed_G: nx.DiGraph, seg_map: dict, seg_offset: dict, cell_nodes: dict):
        G = nx.MultiDiGraph(condensed_G)
        nx.set_node_attributes(G, 0, name="occupied")
        for agent in self.agents:
            if agent["state"] == TrainState.DONE:
                continue 
            pid = agent["handle"]
            r_cur, c_cur, h_cur = self.agents_cur[pid]
            cur = seg_map[self.agents_cur[pid]]
            src = seg_map[self.agents_src[pid]]
            r_dst, c_dst = self.agents_dst[pid]

            if self.on_map[pid]:
                segs = {seg_map[node] for node in cell_nodes[(r_cur, c_cur)]}
                for seg in segs:
                    G.nodes[seg]["occupied"] += 1/condensed_G.nodes[seg]["length"]

            offset = condensed_G.nodes[cur]["length"] - 1 - seg_offset[(r_cur, c_cur, h_cur)]
            offset /= agent["max_speed"]
            if self.norm:
                offset /= self.max_steps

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
        G = nx.MultiDiGraph(undirected_G)
        nx.set_node_attributes(G, False, name='occupied')
        for agent in self.agents:
            # agent has reach the station
            if agent["state"] == TrainState.DONE:
                continue 
            pid = agent["handle"]
            r_cur, c_cur, h_cur = self.agents_cur[pid]
            r_src, c_src, _ = self.agents_src[pid]
            r_dst, c_dst = self.agents_dst[pid]

            if self.on_map[pid]:
                G.nodes[(r_cur, c_cur)]["occupied"] = True

            G.add_node(("agent", pid), ntype="agent", cell=(r_cur, c_cur), heading=h_cur, features=self.features[pid])
            if self.on_map[pid]:
                G.add_edge((r_cur, c_cur), ("agent", pid), etype="occupies")
                G.add_edge(("agent", pid), (r_cur, c_cur), etype="occupies")
            else:
                G.add_edge((r_src, c_src), ("agent", pid), etype="src")
                G.add_edge(("agent", pid), (r_src, c_src), etype="src")

            G.add_edge(("agent", pid), (r_dst, c_dst), etype="dst")
            G.add_edge((r_dst, c_dst), ("agent", pid), etype="dst")

            seen = {(r_cur, c_cur)}
            for r, c, _ in self.routes[pid]:
                if len(seen) > self.near_cnt:
                    break 
                seen.add((r, c))
            seen.remove((r_cur, c_cur))

            for node in seen:
                G.add_edge(("agent", pid), node, etype="near")
                G.add_edge(node, ("agent", pid), etype="near")
            
            for r, c in self.nxt[pid]:
                G.add_edge(("agent", pid), (r, c), etype="next")
                G.add_edge((r, c), ("agent", pid), etype="next")
        return G
    

    def attach_trains_condensed_undirected(self, condensed_G: nx.Graph, seg_map: dict, seg_offset: dict, cell_nodes: dict):
        G = nx.MultiDiGraph(condensed_G)
        nx.set_node_attributes(G, 0, name="occupied")
        for agent in self.agents:
            if agent["state"] == TrainState.DONE:
                continue 
            pid = agent["handle"]
            r_cur, c_cur, h_cur = self.agents_cur[pid]
            r_src, c_src, _ = self.agents_src[pid]
            cur = seg_map[(r_cur, c_cur)]
            src = seg_map[(r_src, c_src)]
            dst = seg_map[self.agents_dst[pid]]

            if self.on_map[pid]:
                segs = {seg_map[(r, c)] for r, c, _ in cell_nodes[(r_cur, c_cur)]}
                for seg in segs:
                    G.nodes[seg]["occupied"] += 1/condensed_G.nodes[seg]["length"]

            offset = condensed_G.nodes[cur]["length"] - 1 - seg_offset[(r_cur, c_cur, h_cur)]
            offset /= agent["max_speed"]
            if self.norm:
                offset /= self.max_steps

            G.add_node(("agent", pid), ntype="agent", cell=(r_cur, c_cur), heading=h_cur, features=self.features[pid] + [offset])
            if self.on_map[pid]:
                G.add_edge(cur, ("agent", pid), etype="occupies")
                G.add_edge(("agent", pid), cur, etype="occupies")
            else:
                G.add_edge(src, ("agent", pid), etype="src")
                G.add_edge(("agent", pid), src, etype="src")

            G.add_edge(("agent", pid), dst, etype="dst")
            G.add_edge(dst, ("agent", pid), etype="dst")

            seen = {cur}
            for r, c, _ in self.routes[pid]:
                if len(seen) > self.near_cnt:
                    break 
                seen.add(seg_map[(r, c)])
            seen.remove(cur)

            for node in seen:
                G.add_edge(("agent", pid), node, etype="near")
                G.add_edge(node, ("agent", pid), etype="near")

            for node in self.nxt_condensed[pid]:
                G.add_edge(("agent", pid), node, etype="next")
                G.add_edge(node, ("agent", pid), etype="next")

        return G
    

    def get_agent_features(self):
        """Computes feature dicts, positions, map status, and malfunction status for each agent."""
        features, agents_cur, agents_src, agents_dst, on_map, malfs = {}, {}, {}, {}, {}, {}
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
            
            state = [int(agent["state"] == s) for s in TrainState]
            head = [int(h_cur==i) for i in range(4)]
            speed = float(agent["speed"])
            malf = agent["malfunction_down_counter"]
            dprt = max(agent["earliest_departure"] - self.time, 0)
            slack = (agent["latest_arrival"] - max(self.time, agent["earliest_departure"]) - remaining / agent["max_speed"])
            if self.norm:
                malf /= self.max_steps
                dprt /= self.max_steps
                slack /= self.max_steps
                remaining /= self.max_steps
            feature = head if self.heading else []
            feature += state + [float(on), float(unreachable), remaining, speed, malf, dprt, slack]

            features[pid] = feature
            agents_cur[pid] = (r_cur, c_cur, h_cur)
            agents_src[pid] = (r_src, c_src, h_src)
            agents_dst[pid] = (r_dst, c_dst)
            on_map[pid] = on
            malfs[pid] = malf > 0 
        
        return features, agents_cur, agents_src, agents_dst, on_map, malfs
    
    def get_routes(self, lossless_G: nx.DiGraph, max_len=None):
        """Creates dict of shortest paths of length max_len for all agents"""
        if not max_len: max_len = self.max_steps
        routes = {}
        for agent in self.agents:
            pid = agent["handle"]
            if agent["state"] == TrainState.DONE:
                continue 
            routes[pid] = self._shortest_path(lossless_G, self.agents_cur[pid], pid, max_len)
        return routes 

    def _shortest_path(self, lossless_G: nx.DiGraph, state, pid, max_len=None):
        """Finds the nodes along the shortest path using lossless_G from TrackGraphs class."""
        if not max_len: max_len = self.max_steps
        dist_i = self.dist[pid]
        d, route, i = dist_i[state], [], 0
        while np.isfinite(d) and d > 0 and i <= max_len:
            route.append(state)
            next_state = None
            for v in lossless_G.successors(state):
                if lossless_G.edges[(state, v)]["etype"] == "move" and dist_i[v] == d-1:
                    next_state = v
                    break
            if not next_state:
                break 
            state = next_state
            d, i = d - 1, i + 1

        return route[1:]
    
    def get_next(self, lossless_G: nx.DiGraph):
        nxt = defaultdict(set)
        for agent in self.agents:
            if agent["state"] == TrainState.DONE:
                continue
            pid = agent["handle"]
            state = self.agents_cur[pid]
            for v in lossless_G.successors(state):
                if lossless_G.edges[(state, v)]["etype"] == "move":
                    r, c, _ = v
                    nxt[pid].add((r, c))
        return nxt
    
    def get_next_condensed(self, condensed_G: nx.DiGraph, seg_map_dir, seg_map_undir):
        nxt = defaultdict(set)
        for agent in self.agents:
            if agent["state"] == TrainState.DONE:
                continue
            pid = agent["handle"]
            state = seg_map_dir[self.agents_cur[pid]]
            for v in condensed_G.successors(state):
                if condensed_G.edges[(state, v)]["etype"] == "move":
                    r, c, _ = condensed_G.nodes[v]["start"]
                    nxt[pid].add(seg_map_undir[(r,c)])
        return nxt









