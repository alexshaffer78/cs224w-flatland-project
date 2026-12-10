import os
import torch
from torch_geometric.data import InMemoryDataset, HeteroData
from torch_geometric.utils import get_laplacian, to_undirected

from .decode import processed_path, FORMULATIONS

# training, val, test seed splits
SPLITS = {
    "train": range(1200),
    "val": range(1200, 1350),
    "test": range(1350, 1500)
}

def track_lap_pe(data: HeteroData, k):
    """Finds PE for induced, undirected graph consisting of only track nodes and 
    move edges"
    data: HeteroData graph 
    k: num PE features of augment data with
    returns: Tensor of dim=2 [agents, positional encoding] 
    """

    eig = data[("track", "move", "track")].edge_index # only consider edges of rel ("track", "move", "track")
    eig = to_undirected(eig, num_nodes=data["track"].num_nodes) # convert to undirected
    eig, w = get_laplacian(eig, num_nodes=data["track"].num_nodes) # L - D, edge_indices eig and weights

    # convert sparse matrix to torch matrix
    L = torch.zeros((data["track"].num_nodes, data["track"].num_nodes)) 
    L[eig[0], eig[1]] = w

    eigen_values, eigen_vecs = torch.linalg.eigh(L) # eigen values and vectors (ascending)
    i = 0
    while i < eigen_values.shape[0] and abs(eigen_values[i]) < 1e-5: # first non-zero eigenvector
        i += 1
    pe = eigen_vecs[:, i:k+i]
    # filler 0s if not enough vectors 
    if pe.shape[1] < k:
        pe = torch.cat([pe, torch.zeros(data["track"].num_nodes, k - pe.shape[1])], dim=1)
    return pe


class FlatlandOutcomeDataset(InMemoryDataset):
    def __init__(self, root, config, policy, formulation, split, mode, transform=None, source_dir="data/processed", pe_k=16, force_reload=False):
        """
        Subclass of InMemoryDataset for FlatlandOutcomeData.
        root: directory where processed dataset is saved and loaded from
        config: string of layout name (either 30x30_5, 30x30_10, 40x40_10, 40x40_2)
        policy: "deadlock_avoidance_heuristic" or "shortest_path"
        formulation: one of ["lossless_directed", "condensed_directed", "lossless_undirected", "condensed_undirected"]
        split: SPLIT (testing, val, split) maps "train", "test", "val" to seeds to generate them
        mode: "factual" or "counterfactual" (factual experiment or counterfactaul experiment)
        source_dir: where datasets are ready from (wherever decode.py saves files)
        pe_k: dimension of positional encoding to use 
        trans

        """
        self.config = config
        self.policy = policy 
        self.formulation = formulation
        self.split = split 
        self.mode = mode 
        self.source_dir = source_dir
        self.pe_k = pe_k

        super().__init__(root, force_reload=force_reload) 
        self.load(self.processed_paths[0]) # load dataset into memory

    @property
    def processed_file_names(self):
        # return file name path names for dataset
        pe = f"_pe{self.pe_k}" if self.pe_k else ""
        return [f"{self.config}_{self.policy}_{self.formulation}_{self.split}_{self.mode}{pe}.pt"]
    
    def process(self):
        """
        Build dataset file. First time dataset made.
        """
        want_factual = (self.mode == "factual") # factual mode or counterfactual mode
        graphs = [] # graphs in dataset
        for seed in SPLITS[self.split]:
            # where to load in PyG graphs from decode.py
            path = processed_path(os.path.join(self.source_dir, self.config), self.policy, self.formulation, seed)
            if not os.path.exists(path):
                continue
            # load PyG graphs for given seed outputted by decode.py
            layout_graphs = torch.load(path, weights_only=False)
            if not layout_graphs:
                continue
            # add Laplacian PE if desired; derived from track nodes so static for whole episode
            if self.pe_k:
                pe = track_lap_pe(layout_graphs[0], self.pe_k)
            # add each graph to list of graphs in the dataset
            for g in layout_graphs:
                is_factual = (g.hold_handle.item() == -1) # no hold (factual graph without intervention)
                if is_factual != want_factual:
                    continue 
                if self.pe_k:
                    # add positional encoding
                    g["track"].pe = pe
                graphs.append(g)

        self.save(graphs, self.processed_paths[0])

