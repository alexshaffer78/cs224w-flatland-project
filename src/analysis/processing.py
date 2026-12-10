import json
from pathlib import Path
import pandas as pd

EXCLUDE = ("timing", "chk")

def read_json(path):
    with open(path) as f:
        return json.load(f)

def load_runs(root="data/results"):
    """
    Loads training results at root into a datafrae
    """
    rows = []
    for run in sorted(Path(root).iterdir()):
        if not (run/"test_metrics.json").exists() or not (run/"config.json").exists() or not (run/"run_info.json").exists():
            continue  
        cfg = read_json(run/"config.json")

        if cfg.get("extra", "").startswith(EXCLUDE):
            continue

        run_info = read_json(run/"run_info.json")
        test_metrics = read_json(run/"test_metrics.json")

        df_val = pd.read_json(run / "metrics.jsonl", lines=True)
        best = df_val[df_val["epoch"] == run_info["best_epoch"]].iloc[0]
        best_dict = best.filter(regex="^val/").to_dict()
        row = {**cfg, **run_info, **test_metrics, **best_dict}
        rows.append(row)
    df = pd.DataFrame(rows)
    return df



