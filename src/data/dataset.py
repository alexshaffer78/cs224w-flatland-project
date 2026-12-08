import os
import torch
from torch_geometric.data import InMemoryDataset, HeteroData
from torch_geometric.utils import get_laplacian, to_undirected

from .decode import processed_path, FORMULATIONS

SPLITS = {
    "train": range(1200),
    "val": range(1200, 1350),
    "test": range(1350, 1500)
}

def track_lap_pe(data: HeteroData, k):
    eig = data[("track", "move", "track")].edge_index
    eig = to_undirected(eig, num_nodes=data["track"].num_nodes)
    eig, w = get_laplacian(eig, num_nodes=data["track"].num_nodes)
    L = torch.zeros((data["track"].num_nodes, data["track"].num_nodes))
    L[eig[0], eig[1]] = w
    eigen_values, eigen_vecs = torch.linalg.eigh(L)
    i = 0
    while i < eigen_values.shape[0] and abs(eigen_values[i]) < 1e-5:
        i += 1
    pe = eigen_vecs[:, i:k+i]
    if pe.shape[1] < k:
        pe = torch.cat([pe, torch.zeros(data["track"].num_nodes, k - pe.shape[1])], dim=1)
    return pe


class FlatlandOutcomeDataset(InMemoryDataset):
    def __init__(self, root, config, policy, formulation, split, mode, source_dir="data/processed", pe_k=16, transform=None, force_reload=False):
        self.config = config
        self.policy = policy 
        self.formulation = formulation
        self.split = split 
        self.mode = mode 
        self.source_dir = source_dir
        self.pe_k = pe_k

        super().__init__(root, transform=transform, force_reload=force_reload)
        self.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        pe = f"_pe{self.pe_k}" if self.pe_k else ""
        return [f"{self.config}_{self.policy}_{self.formulation}_{self.split}_{self.mode}{pe}.pt"]
    
    def process(self):
        want_factual = (self.mode == "factual")
        graphs = []
        for seed in SPLITS[self.split]:
            path = processed_path(os.path.join(self.source_dir, self.config), self.policy, self.formulation, seed)
            if not os.path.exists(path):
                continue
            layout_graphs = torch.load(path, weights_only=False)
            if not layout_graphs:
                continue
            if self.pe_k:
                pe = track_lap_pe(layout_graphs[0], self.pe_k)

            for g in layout_graphs:
                is_factual = (g.hold_handle.item() == -1)
                if is_factual != want_factual:
                    continue 
                if self.pe_k:
                    g["track"].pe = pe
                graphs.append(g)

        self.save(graphs, self.processed_paths[0])

