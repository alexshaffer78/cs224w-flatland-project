import torch
from torch_geometric.data import HeteroData
from src.graph.rail_encoding import TrackGraphs
from src.graph.train_encoding import TrainGraphs
from src.graph.pyg_encoding import convert_to_pyg
from src.data.envs import make_env
from flatland.envs.observations import FullEnvObservation
from src.data.data_generator import get_snapshot
from src.data.decode import snap_to_trains_pyg
from src.data.utils import get_agents
from src.data.dataset import track_lap_pe
from flatland.envs.step_utils.states import TrainState

class FlatlandGraphEnv:
    """Creates a wrapper for Flatland env that gives observations in PyG graph form"""
    def __init__(self, layout_cfg, formulation="condensed_undirected", pe_k=16, near_cnt=3):
        """
        layout_cfg: environment configuration
        pe_k: dimension of positional encoding
        """
        self.layout_cfg = layout_cfg
        self.formulation = formulation
        self.pe_k = pe_k
        self.near_cnt = near_cnt
        self.env = None
        self.tracks_graph = None
        self.pe = None
        self.handles = None
        self.action_required = None
    
    def reset(self, seed):
        """Wraps make_env function to reset environment on a know seed"""
        result = make_env(seed, self.layout_cfg, obs_builder=FullEnvObservation())
        if result is None:
            raise ValueError(f"env generation failed for seed {seed}")
        self.env, _ = result
        self.tracks_graph = TrackGraphs(self.env.rail.grid)
        self.handles = self.env.get_agent_handles()
        info = self.env.get_info_dict()
        self.action_required = info["action_required"]
        self.pe = None
        return self.observe()

    def observe(self):
        """
        Converts environment observation from Flatland rail env to PyG graph.
        The track_graph TrackGraph() is built once at the beginning of an episodes reducing compute.
        The train_graph() TrainGrain() is built every timestep by adding agents according to their
        current configuration in the rail network.

        Returns: HeteroData of rail network at time t
        """
        agents = get_agents(self.env.agents)
        # turn tracks_graph (fixed for episode so save as attribute) into trains_graph
        train_graphs = TrainGraphs(self.tracks_graph, agents, self.env.distance_map.get(), self.env._elapsed_steps, self.env._max_episode_steps, self.near_cnt, heading=False)
        # turns TrainGraphs into PyG heterodata
        g = snap_to_trains_pyg(train_graphs, self.formulation)
        if g is None:
            return None
        # compute extra features 
        extra = torch.zeros((g["agent"].x.shape[0], 3))
        extra[:, 2] = self.env._elapsed_steps / self.env._max_episode_steps
        g["agent"].x = torch.cat([g["agent"].x, extra], dim=1)
        # add positional encoding if required; this condition can only hold first env step
        if self.pe is None and self.pe_k > 0:
            # avoid building the positional encoding more than once since purely determined by track strucure 
            # this a major advantage of our positional encoding formulation
            self.pe = track_lap_pe(g, self.pe_k)
        if self.pe is not None:
            g["track"].pe = self.pe
        handles = g["agent"].handle.tolist()
        required = []
        for handle in handles:
            required.append(bool(self.action_required[handle]))
        # figure out which agents are required to act at a given timestep
        g["agent"].action_required = torch.tensor(required) 
        return g
    
    def step(self, actions):
        """env step function wrapper. Returns graph observation, rewards, and done flag"""
        _, rewards, dones, info = self.env.step(actions)
        self.action_required = info["action_required"]
        rwds = []
        for h in self.handles:
            rwds.append(rewards[h])
        rwds = torch.tensor(rwds, dtype=torch.float)
        return self.observe(), rwds, dones["__all__"], info
    
    def episode_stats(self):
        """computes summary statistics for an episode"""
        n = len(self.env.agents)
        arrived, on_time, delays = 0, 0, 0
        for agent in self.env.agents:
            if agent.state == TrainState.DONE:
                arrived += 1
                if (agent.arrival_time - agent.latest_arrival) <= 0:
                    on_time += 1
                delays += max(0, (agent.arrival_time - agent.latest_arrival))
            else:
                delays += max(0, (self.env._max_episode_steps - agent.latest_arrival))
        return {
            "n_agents": n,
            "arrived": arrived,
            "on_time": on_time,
            "mean_delay": delays / n,
            "steps": self.env._elapsed_steps,
        }


        







        

