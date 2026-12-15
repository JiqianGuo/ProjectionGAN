"""CSV outputs and experiment discovery."""
import csv
import re
from pathlib import Path
import numpy as np



def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def natural_sort_key(s):
    s = str(s)
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)]


def get_experiment_dirs(root_dir):
    """
    Read E0_*, E1_*, ... experiment directories in natural order.
    """
    exp_dirs = []
    root_dir = Path(root_dir)

    if not root_dir.exists():
        raise FileNotFoundError(f"Experiment root not found: {root_dir}")

    for p in root_dir.iterdir():
        if not p.is_dir():
            continue
        if re.match(r"^E\d+_", p.name):
            exp_dirs.append(p)

    exp_dirs = sorted(exp_dirs, key=lambda x: natural_sort_key(x.name))
    return exp_dirs


def write_metrics_csv(rows, csv_path):
    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(rows, csv_path):
    if not rows:
        return

    metric_keys = [
        "elongation", "aspect_ratio", "flatness", "sphericity", "convexity",
        "sphericity_3d", "roundness_3d", "convexity_3d",
        "wl_aspect_ratio_3d", "tl_ratio", "tw_ratio"
    ]

    summary_rows = []
    for key in metric_keys:
        vals = np.array([r[key] for r in rows], dtype=np.float64)
        finite_vals = vals[np.isfinite(vals)]
        summary_rows.append({
            "metric": key,
            "count_valid": int(len(finite_vals)),
            "mean": float(np.mean(finite_vals)) if len(finite_vals) else np.nan,
            "std": float(np.std(finite_vals)) if len(finite_vals) else np.nan,
            "min": float(np.min(finite_vals)) if len(finite_vals) else np.nan,
            "max": float(np.max(finite_vals)) if len(finite_vals) else np.nan,
        })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["metric", "count_valid", "mean", "std", "min", "max"]
        )
        writer.writeheader()
        writer.writerows(summary_rows)
