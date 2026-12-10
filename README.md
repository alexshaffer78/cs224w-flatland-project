# From Prediction to Control: Graph Learning for Rail Network Train Coordination
The code in this repository studies delay propagation in simulated stochastic rail networks using graph learning for CS 224W final project. We make the full dataset available at [alexshaf/flatland-delay-data](https://huggingface.co/datasets/alexshaf/flatland-delay-data). It also contains RL train scripts for training agents using GNN policy, actor in environment.
## Data
All data is generated with [Flatland 4.3.0](https://github.com/flatland-association/flatland-rl) 

We provide three ways to access the data.

### Running data generation scripts (local)

Data generation has two steps. First collect environment rollouts and then turn these into graphs. 

1. To run data generation run

```bash
python -m src.data.data_generator --policy <policy_name> --seeds 0 1500 \
--config configs/<layout>.yaml --out data/raw/<layout>
```
with `<policy_name>`: `shortest_path` or `deadlock_avoidance_heuristic` and `<layout>`: `30x30_5`, `30x30_10`, `40x40_10` or `40x40_20`

This creates folders `data/raw/<layout>/<policy_name>/layout_00000.pkl`, ..., `data/raw/<layout>/<policy_name>/layout_01499.pkl`(folders created automatically on run)

2. To turn these into PyG graphs run

```bash
python -m src.data.decode --policy <policy> --seeds 0 1500 \
--raw data/raw/<layout> --out data/processed/<layout>
```
with `<policy_name>`: `shortest_path` or `deadlock_avoidance_heuristic` and `<layout>`: `30x30_5`, `30x30_10`, `40x40_10` or `40x40_20`

Converts every snapshot and hold scenario into PyG `HeteroData` graphs for all four formulations. Creates folders `data/processed/<layout>/<policy>/<formulation>/layout_00000.pt` ... `data/processed/<layout>/<policy>/<formulation>/layout_01499.pt`

When the first call to `train()` `src/train/gnn_train.py` the PyG dataset will be created

### Running data generation scripts (modal)

If you have a Modal account want to run the data generation scripts yourself, we recommend using modal to generate all data. `modal_app.py` combine the raw and processing code, generating the whole dataset.

```bash
modal run --detach modal_app.py
```
This saves the the PyG data in Modal volume where you can also running training scripts. 

### Downloading data (hugging face)

We make the full dataset available at [alexshaf/flatland-delay-data](https://huggingface.co/datasets/alexshaf/flatland-delay-data), so you can skip generation entirely. It contains: 
- `pyg_datasets/processed/`: the collated PyG datasets used for training (about 68 GB), loadable directly (we recommend this!!!)
  with `FlatlandOutcomeDataset`
- `raw/<layout>_<policy>.tar`: raw rollouts, one archive per layout and policy, for regenerating graphs with `decode.py`

Download into `data/` so paths match the code. 

## Repository Overview
Below is an overview of the directory. For an overview of .ipynb see the notebooks section
- src/graph/: we recommend starting here
    - rail_encoding.py: encodes a flatland environment rail network into networkx graphs
    - train_encoding.py: adds agent nodes into the track graph
    - pyg_encoding.py: turns the graph into a PyG HeteroData graph 
    - util_encoding.py: some plotting functions 
- src/data/ contains the methods for data collection and analysis
    - config.py: object that specifies parameters to generate flatland rail env (network structure determined by a random seed)
    - envs.py: function to turn config into env 
    - policies.py: initializes policies for prediction phase of project
    - rollout.py: functions for rolling out a policy
    - data_generator.py: uses functions in rollout to roll a policy out and collect data (stored .pkl)
    - decode.py: loads in .pkl files stored by data_generator.py, saves graph files
    - dataset.py: compute track_lap_pe() laplacian PE; processs the output of decode.py into PyG datasets 
    - utils.py: contains get_agents() function which stores important agent features into a dict 
- src/models/
    - model.py: heterogeneous GNN with message passing and choice of convolution layer type (RGCNmean, RGCNmax, heterogeneous GIN)
- src/train/
    - gnn_train.py: contains train() function which trains a GNN on graphs 
    - run_cfg.py: contains config dataclass for train()
- src/rl/
    - graph_env.py: wrapper for Flatland env that produces PyG graph observation
    - ppo.py: training scripts for ppo
    - rl_cfg.py: config dataclass for rl training 
- src/analysis/
    - processing.py: convenience function turning evaluations jsons into df
- src/envs/
    - this is currently an empty folder but we intend to continue our Flatland project after the CS 224W is over and this is where you'll be able to find more extensive environment wrappers for reward engineering and a more detail RL and control phase of the project
## Notebooks
Ordered by importance 
- notebooks/analysis/
    - ablation_test_set.ipynb: corresponds to Experiment 1 and 2 from medium post
    - best_model_selection.ipynb: uses val set pick best models based on experiment 2, informs experiment 3 design decisions
    - final_models_analysis.ipynb: evluations models from Experiment 3
    - final_models_generalization.ipynb: crux of experiment three, test how models train on one environment scale, num of agents config generalize to other configs
- notebooks/rl/
    - rl_analysis.ipynb: plots of key evaluation metrics from rl runs
    - rl_test.ipynb: small test to make sure code runs 
- statistics.ipynb: computes statistics over training; you need the raw data for this 
- train_graph_encodings.ipynb: comprehesive overview of track_graphs in train graphs object from src/graphs/train_encoding.py
- notebooks/scratch: only partially commented; principally environment exploration
- create_pyg_dataset.ipynb: use dataset.py here and make sure you have data/processed (see step 2 of data generation); if you download the datasets from hugging face you won't have the graphs but the notebooks are still useful for syntax
- data_loader_test.ipynb: test of decode.py
## Training
To train GNNs locally just run train() function on a config RunCfg() object. However, we recommend training in modal (you'll save lots of time and you get 30 dollars of free compute a month!)
To run the training scripts run 
```bash
modal run --detach modal_train.py --stage <stage>
```
- If  `<stage>` is `full`  this runs experiments 1 and 2
- If `<stage>` is `final`  this runs experiments 3

## RL Training 
To train locally run train_rl(). This can be run locally, but runs should be done on modal preferably. 
```bash
modal run --detach modal_rl.py
```

## Citations

Mohanty, S., Nygren, E., Laurent, F., Schneider, M., Scheller, C., Bhattacharya, N., Watson, J., Egli, A., Eichenberger, C., Baumberger, C., Vienken, G., Sturm, I., Sartoretti, G., & Spigler, G. (2020). *Flatland-RL: Multi-Agent Reinforcement Learning on Trains.* arXiv:2012.05893.
[https://arxiv.org/abs/2012.05893](https://arxiv.org/abs/2012.05893)

We write the code in `notebooks/`, `src/graph/`, `src/data/`, `src/models/`, `src/rl/`, `src/train/`, `src/analysis/`. We use AI to help us write the modal launch scripts `modal_app.py`, `modal_train.py`, `modal_rl.py` and deal with modal quirks. 