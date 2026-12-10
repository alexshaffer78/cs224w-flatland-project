from src.models.model import Model
from .graph_env import FlatlandGraphEnv
from src.data.config import Config
from src.data.data_generator import load_config

import torch
from torch_geometric.data import Batch
from torch.distributions import Categorical
from src.train.gnn_train import set_seed, write_json

import os
import time
import random
from dataclasses import asdict
import json

FORWARD = 2
EPSILON = 1e-8

def build_policy(cfg, g):
    """Builds policy according to RL config. 
    Takes in observation graph to extract node and relation types.
    """
    node_types, rel_types = g.metadata()
    in_features = {node_type: g[node_type].x.shape[1] for node_type in node_types}
    target_sizes = {"policy": 5, "value": 1} # discrete action space Stop, NESW

    # initialize GNN model
    model = Model(node_types=node_types,
        rel_types=rel_types,
        in_features=in_features,
        hidden_size=cfg.hidden_size,
        hidden_factor=cfg.hidden_factor,
        num_layers=cfg.num_layers,
        conv = cfg.conv,
        dropout=cfg.dropout,
        pe_k = cfg.pe_k,
        pe_sign= cfg.pe_sign,
        target_sizes=target_sizes
    )

    return model

def collect_rollout(graph_env: FlatlandGraphEnv, model, seeds, min_steps):
    """Collects PPO policy rollout
    seeds: list of seed to generate layouts to collect data on
    min_steps: minimum number of environment steps in rollout
    """
    random.shuffle(seeds)
    model.to("cpu")
    model.eval()
    episodes, total_steps, num_episode = [], 0, 0
    with torch.no_grad():
        while total_steps < min_steps:
            # stores episode rewards and transition
            episode = {"rewards": [], "transitions": []}
            try:
                obs = graph_env.reset(seeds[num_episode])
            except ValueError:
                num_episode += 1
                continue
            done, t = False, 0
            # rollout until episode terminates
            while not done:
                # default action; doesn't actually impact policy
                actions = {handle: FORWARD for handle in graph_env.handles}
                if obs is not None:
                    out = model(obs)
                    # action distribution
                    dist = Categorical(logits = out["policy"])
                    act = dist.sample() # sample action
                    log_prob = dist.log_prob(act) # compute its log probability
                    handles = obs["agent"].handle.tolist()
                    # find which agents need to act
                    action_required = obs["agent"].action_required 
                    agents_required = torch.nonzero(action_required).squeeze(-1)
                    handles_required = []
                    # agents who need to act
                    if agents_required.shape[0]:   
                        # indices of agents who need to act
                        for idx in agents_required:
                            # find handle
                            handle = handles[idx.item()]
                            # find action decision
                            actions[handle] = act[idx].item()
                            handles_required.append(handles[idx.item()])
                        # store transition if there are agents who need to act
                        episode["transitions"].append({
                            "obs": obs,
                            "t": t,
                            "agent_required": agents_required,
                            "handles_required": torch.tensor(handles_required),
                            "action": act[agents_required],
                            "log_prob": log_prob[agents_required],
                            "values": out["value"][agents_required]}
                        )
                # step environment 
                obs, rewards, done, _ = graph_env.step(actions)
                # normalize rewards so scale for value function and doesn't overwhelm policy loss
                rewards /= graph_env.env._max_episode_steps
                episode["rewards"].append(rewards)
                t += 1
            episode["rewards"] = torch.stack(episode["rewards"])   
            episode["stats"] = graph_env.episode_stats()
            episodes.append(episode) # add episode
            total_steps += t
            num_episode += 1
    return episodes 

def compute_returns(episodes, gamma):
    """Computes returns for each episode with gamma discount factor"""
    transitions_all = []
    for episode in episodes:
        rewards = episode["rewards"]
        returns = torch.zeros_like(rewards)
        running_total = torch.zeros(rewards.shape[1]) 
        # iterate from end of episode compute monte carlo returns
        for i in reversed(range(rewards.shape[0])):
            running_total = rewards[i] + gamma * running_total 
            returns[i] = running_total 
        for transition in episode["transitions"]:
            # calculate advantage
            ret = returns[transition["t"], transition["handles_required"]]
            adv = ret - transition["values"]
            transitions_all.append({
                **transition,
                "return": ret,
                "adv": adv}
            )
    # store all transitions 
    return transitions_all


def ppo_update(model, optim, transitions, cfg, device):
    """
    Update step for PPO
    transitions: output of compute_returns()
    """
    adv = torch.concat([transition["adv"] for transition in transitions])
    adv_mean = adv.mean()
    adv_std = adv.std()
    model.train()
    # logging stats 
    stats = {"policy_loss": [], "value_loss": [], "entropy": []}
    model.to(device)
    for epoch in range(cfg.epochs):
        random.shuffle(transitions)
        # iterate through data minibatches and update policy, value function with GNN backbone
        for i in range(0, len(transitions), cfg.minibatch_graphs):
            minibatch = transitions[i: i + cfg.minibatch_graphs]
            # batch the graph observations
            batch = Batch.from_data_list([transition["obs"] for transition in minibatch]).to(device)
            ptr = batch["agent"].ptr # where each rows agent rows start
            rows = [] # row indices of all relevant agents 
            actions, old_log_prob, ret, adv = [], [], [], []

            # find which transitions required agents to action
            for j, transition in enumerate(minibatch):
                rows.append(transition["agent_required"].to(device) + ptr[j]) # which observations we'll update based on (ones where an agent made a decision)
                actions.append(transition["action"]) # all actions 
                old_log_prob.append(transition["log_prob"])
                ret.append(transition["return"])
                adv.append(transition["adv"])
            rows, actions, old_log_prob = torch.concat(rows) , torch.concat(actions).to(device) , torch.concat(old_log_prob).to(device) 
            # normalize advantage
            ret, adv = torch.concat(ret).to(device) , ((torch.concat(adv) - adv_mean) / (adv_std + EPSILON)).to(device) 


            # PPO loss computation
            out = model(batch)
            dist = Categorical(logits=out["policy"][rows])
            new_log_prob = dist.log_prob(actions)
            ratio = torch.exp(new_log_prob - old_log_prob)
            clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)
            policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
            value_loss = torch.nn.functional.mse_loss(out["value"][rows], ret)
            entropy = dist.entropy().mean()
            loss = policy_loss + 0.5 * value_loss - cfg.ent_coef * entropy

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optim.step()
            stats["policy_loss"].append(policy_loss.item())
            stats["value_loss"].append(value_loss.item())
            stats["entropy"].append(entropy.item())
    # average returned metrics over minibatches
    return {key: sum(val)/len(val) for key, val in stats.items()}

def rl_run_name(cfg):
    """naming function helper for RL runs"""
    name = f"{cfg.layout}-ppo-{cfg.formulation}-{cfg.conv}-l{cfg.num_layers}-h{cfg.hidden_size}-s{cfg.seed}"
    if cfg.extra:
        name += f"-{cfg.extra}"
    return name

def log_row(path, row):
    """logging helper"""
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")

def train_rl(cfg, commit_fn=lambda: None, device="cpu"):
    """
    Training loop for RL
    commit_fn is for modal volume commits (local training None)
    """

    set_seed(cfg.seed) # sets seed for replicability
    run_dir = os.path.join(cfg.out_root, rl_run_name(cfg)) # where to log everything
    os.makedirs(run_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    if os.path.exists(metrics_path):
        os.remove(metrics_path)
    # load environment config from configs/
    layout_cfg = Config(**load_config(os.path.join(cfg.config_dir, f"{cfg.layout}.yaml")))

    # initialize graph_env
    graph_env = FlatlandGraphEnv(layout_cfg, cfg.formulation, cfg.pe_k)
    train_seeds = [seed for seed in range(*cfg.train_seeds)]
    eval_seeds = [seed for seed in range(*cfg.eval_seeds)]
    eval_seeds = eval_seeds[:cfg.num_eval]
    # get graph to build model with by reseting until valid seed
    g = graph_env.reset(train_seeds[0])
    while g is None: 
        g, _, _, _ = graph_env.step({h: FORWARD for h in graph_env.handles})
    model = build_policy(cfg, g)
    # use Adam for optimizer 
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    n_params = sum(p.numel() for p in model.parameters())

    write_json(os.path.join(run_dir, "config.json"), asdict(cfg))
    write_json(os.path.join(run_dir, "run_info.json"), {"run_name": rl_run_name(cfg), "n_params": n_params, "device": device})
    commit_fn()

    update, env_steps, best_eval = 0, 0, -1.0
    start = time.time()
    
    summary = eval_rollout(graph_env, model, eval_seeds) # baseline performance
    log_row(metrics_path, {"update": 0, "env_steps": 0, **summary})

    env_steps, update, best_eval = 0, 0, -1
    # training loop updates model and logs metrics, evaluate every cfg.eval_every steps
    while env_steps < cfg.max_steps and time.time() - start < cfg.time_limit_h * 3600:
        # this is the only training piece 
        episodes = collect_rollout(graph_env, model, train_seeds, cfg.min_steps)
        env_steps += sum(ep["rewards"].shape[0] for ep in episodes)
        transitions_all = compute_returns(episodes, cfg.gamma)
        summary = ppo_update(model, optim, transitions_all, cfg, device)
        update += 1

        # logging and evaluation
        n = sum(ep["stats"]["n_agents"] for ep in episodes)
        row = {"update": update, "env_steps": env_steps,
               "n_episodes": len(episodes), 
               "n_transitions": len(transitions_all), 
               **summary,
               "train/arrived": sum(ep["stats"]["arrived"] for ep in episodes)/n,
               "train/on_time": sum(ep["stats"]["on_time"] for ep in episodes)/n,
               "train/ep_return": sum(ep["rewards"].sum().item() for ep in episodes)/len(episodes)}
        
        if not (update % cfg.eval_every):
            eval_summary = eval_rollout(graph_env, model, eval_seeds)
            row.update(eval_summary)
            if eval_summary["eval/arrived"] > best_eval:
                best_eval = eval_summary["eval/arrived"]
                torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
        
        log_row(metrics_path, row)
        arrived, entropy = row['train/arrived'], summary['entropy']
        print(f"update {update}: steps {env_steps}, arrived {arrived}, entropy {entropy}")

        if update % cfg.ckpt_every == 0:
            torch.save(model.state_dict(), os.path.join(run_dir, "last.pt"))
            commit_fn()

    torch.save(model.state_dict(), os.path.join(run_dir, "last.pt"))
    commit_fn()
    return run_dir



def eval_rollout(graph_env, model, seeds):
    """
    Helper to run evaluation rollout on graph, model and test seed of seeds for environment generation.
    Similar to collect_rollout.
    """
    with torch.no_grad():
        model.to("cpu")
        model.eval()
        results = []
        for seed in seeds:
            try:
                obs = graph_env.reset(seed)
            except ValueError:
                continue
            done = False
            while not done:
                actions = {h: FORWARD for h in graph_env.handles}
                if obs is not None:
                    dist = Categorical(logits=model(obs)["policy"])
                    act = dist.sample()
                    handles = obs["agent"].handle.tolist()
                    action_required = obs["agent"].action_required
                    agents_required = torch.nonzero(action_required).squeeze(-1)
                    if agents_required.shape[0]:   
                        for idx in agents_required:
                            handle = handles[idx.item()]
                            actions[handle] = act[idx].item()
                obs, _, done, _ = graph_env.step(actions)
            results.append(graph_env.episode_stats())
        n = sum(result["n_agents"] for result in results)
        return {
            "eval/arrived": sum(r["arrived"] for r in results)/n,
            "eval/on_time": sum(r["on_time"] for r in results)/n,
            "eval/mean_delay": sum(r["mean_delay"] for r in results)/len(results),
            "eval/steps": sum(r["steps"] for r in results)/len(results),
        }
                    








                            

                        




