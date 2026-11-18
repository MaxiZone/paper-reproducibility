"""Equal-weight tool summaries; seed and tool variability remain separate."""

import argparse
from pathlib import Path
import pandas as pd
from training.comparison import MODELS, SEEDS, TOOLS


def summarize(frame):
    frame = frame.copy()
    if "display" not in frame:
        frame["display"] = frame.model
    if "policy" not in frame:
        frame["policy"] = "fixed_0.5"
    if set(frame.model) != set(MODELS):
        raise ValueError("Expected all seven models")
    keys = ["model", "display", "policy"]
    metadata = {"seed", "epoch", "n_images", "n_positive", "n_empty", "tp", "fp", "fn", "tn"}
    metrics = [
        c
        for c in frame.select_dtypes("number").columns
        if c not in metadata and (not c.endswith(("_n_valid", "_n_positive")))
    ]
    rows = []
    for name, group in frame.groupby(keys, sort=False):
        expected = {(g, s) for g in TOOLS for s in SEEDS}
        if len(group) != 20 or set(zip(group.fold, group.seed)) != expected:
            raise ValueError("Incomplete or duplicated model/fold/seed results")
        tools = group.groupby("fold")[metrics].mean()
        seeds = group.groupby("seed")[metrics].mean()
        row = dict(zip(keys, name), n_tools=4, n_seeds=5)
        for metric in metrics:
            row[metric + "_mean"] = tools[metric].mean()
            row[metric + "_sd_tools"] = tools[metric].std(ddof=1)
            row[metric + "_sd_seeds"] = seeds[metric].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Use a new output file")
    result = summarize(pd.read_csv(a.runs))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(a.output, index=False, float_format="%.10g")
