#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import csv
import argparse
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

# =========================
# Config
# =========================
parser = argparse.ArgumentParser(
    description="Aggregate and plot vLLM benchmark results produced by benchmark_test.py"
)
parser.add_argument(
    "--results-dir",
    default="logs/json",
    help="Directory of per-run result folders (default: logs/json, where benchmark_test.py writes)",
)
parser.add_argument(
    "--output-dir",
    default="benchmarks",
    help="Directory to write plots and the aggregate CSV into (default: benchmarks)",
)
args = parser.parse_args()

BASE_DIR = args.results_dir
OUT_DIR = args.output_dir
os.makedirs(OUT_DIR, exist_ok=True)

PLOT_TPOT_PATH       = os.path.join(OUT_DIR, "benchmark_comparison.png")
PLOT_SPEEDUP_W4_PATH = os.path.join(OUT_DIR, "speedup_W4A16_vs_W16A16.png")
PLOT_SPEEDUP_W8_PATH = os.path.join(OUT_DIR, "speedup_W8A8_vs_W16A16.png")
CSV_PATH             = os.path.join(OUT_DIR, "aggregate_results.csv")

# =========================
# Helpers
# =========================
def parse_dir_name(dir_name: str):
    # <MODEL>_<INT>_<FRAC>_<TS> → QPS=INT.FRAC
    m = re.match(r'^([^_]+)_(\d+)_(\d+)_\d+$', dir_name)
    if m:
        return m.group(1), float(f"{m.group(2)}.{m.group(3)}")
    # <MODEL>_<INT>_<TS> → QPS=INT
    m = re.match(r'^([^_]+)_(\d+)_\d+$', dir_name)
    if m:
        return m.group(1), float(m.group(2))
    return None, None

def extract_metrics(payload: dict):
    # TPOT
    if "mean_tpot_ms" in payload:
        tpot_s = payload["mean_tpot_ms"] / 1000.0
    else:
        tpot_s = payload.get("tpot")
    # TTFT
    if "mean_ttft_ms" in payload:
        ttft_s = payload["mean_ttft_ms"] / 1000.0
    else:
        ttft_s = payload.get("ttft")
    # Throughput
    thr = payload.get("request_throughput") or payload.get("request_rate") or payload.get("throughput")
    return tpot_s, ttft_s, thr

def fmt_val(v, places=3):
    if isinstance(v, (int, float)):
        return f"{v:.{places}f}"
    return "—"

def decimal_formatter(x, _):
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"

# =========================
# Load results
# =========================
results = defaultdict(dict)  # model -> {qps: {"tpot":..., "ttft":..., "thr":...}}

for dirname in sorted(os.listdir(BASE_DIR)):
    dirpath = os.path.join(BASE_DIR, dirname)
    if not os.path.isdir(dirpath) or dirname.startswith("."):
        continue
    model, qps = parse_dir_name(dirname)
    if model is None:
        continue
    json_files = [f for f in os.listdir(dirpath) if f.endswith(".json")]
    if not json_files:
        continue
    json_path = os.path.join(dirpath, sorted(json_files)[0])
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
        tpot_s, ttft_s, thr = extract_metrics(data)
        results[model][qps] = {"tpot": tpot_s, "ttft": ttft_s, "thr": thr}
    except Exception as e:
        print(f"Failed to load {json_path}: {e}")

models = sorted(results.keys())
all_qps = sorted({q for md in results.values() for q in md.keys()})

# =========================
# Save aggregated CSV
# =========================
with open(CSV_PATH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "qps", "tpot_s", "ttft_s", "throughput"])
    for m in models:
        for q in sorted(results[m].keys()):
            r = results[m][q]
            w.writerow([m, q, r.get("tpot"), r.get("ttft"), r.get("thr")])
print(f"Saved aggregate CSV → {CSV_PATH}")

# =========================
# Plot 1: TPOT vs QPS
# =========================
plt.figure(figsize=(12, 7))
markers = {"W4A16": "o", "W8A8": "^", "W16A16": "s"}
colors  = {"W4A16": "blue", "W8A8": "green", "W16A16": "red"}

for m in models:
    qps = sorted(results[m].keys())
    tpot = [results[m][q]["tpot"] for q in qps if results[m][q]["tpot"] is not None]
    qps  = [q for q in qps if results[m][q]["tpot"] is not None]
    if not qps: continue
    plt.plot(qps, tpot,
             marker=markers.get(m, "o"),
             color=colors.get(m, "black"),
             linestyle="--",
             linewidth=2,
             markersize=7,
             label=m)

ax = plt.gca()
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(all_qps)
ax.xaxis.set_major_formatter(FuncFormatter(decimal_formatter))
ax.xaxis.set_minor_formatter(NullFormatter())

all_tpots = [results[m][q]["tpot"] for m in models for q in results[m] if results[m][q]["tpot"]]
if all_tpots:
    y_ticks = np.geomspace(min(all_tpots), max(all_tpots), 6)
    ax.set_yticks(y_ticks)
ax.yaxis.set_major_formatter(FuncFormatter(decimal_formatter))
ax.yaxis.set_minor_formatter(NullFormatter())

plt.xlabel("Query Rate (QPS)")
plt.ylabel("Time Per Output Token (seconds)")
plt.title("Model Performance Comparison: TPOT vs QPS")
plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig(PLOT_TPOT_PATH, dpi=300, bbox_inches="tight")
print(f"Saved TPOT plot → {PLOT_TPOT_PATH}")
plt.show()

# =========================
# Plot 2: Speedup W4A16 vs W16A16
# =========================
if "W4A16" in results and "W16A16" in results:
    qps_vals = sorted(set(results["W4A16"].keys()) & set(results["W16A16"].keys()))
    speedup = []
    for q in qps_vals:
        t_ref = results["W16A16"][q]["tpot"]
        t_cmp = results["W4A16"][q]["tpot"]
        if t_ref and t_cmp:
            speedup.append(t_ref / t_cmp)
        else:
            speedup.append(None)

    plt.figure(figsize=(10, 6))
    plt.plot(qps_vals, speedup, marker="o", color="blue", linestyle="--", linewidth=2, markersize=7)
    plt.xlabel("Query Rate (QPS)")
    plt.ylabel("Speedup over W16A16")
    plt.title("Speedup: W4A16 vs W16A16")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.xticks(qps_vals, [decimal_formatter(x, None) for x in qps_vals])
    plt.tight_layout()
    plt.savefig(PLOT_SPEEDUP_W4_PATH, dpi=300, bbox_inches="tight")
    print(f"Saved W4A16 speedup plot → {PLOT_SPEEDUP_W4_PATH}")
    plt.show()

    # Print max speedup
    valid_speedups = [s for s in speedup if s is not None]
    if valid_speedups:
        print(f"Maximum speedup W4A16 vs W16A16: {max(valid_speedups):.2f}x")

# =========================
# Plot 3: Speedup W8A8 vs W16A16
# =========================
if "W8A8" in results and "W16A16" in results:
    qps_vals = sorted(set(results["W8A8"].keys()) & set(results["W16A16"].keys()))
    speedup = []
    for q in qps_vals:
        t_ref = results["W16A16"][q]["tpot"]
        t_cmp = results["W8A8"][q]["tpot"]
        if t_ref and t_cmp:
            speedup.append(t_ref / t_cmp)
        else:
            speedup.append(None)

    plt.figure(figsize=(10, 6))
    plt.plot(qps_vals, speedup, marker="^", color="green", linestyle="--", linewidth=2, markersize=7)
    plt.xlabel("Query Rate (QPS)")
    plt.ylabel("Speedup over W16A16")
    plt.title("Speedup: W8A8 vs W16A16")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.xticks(qps_vals, [decimal_formatter(x, None) for x in qps_vals])
    plt.tight_layout()
    plt.savefig(PLOT_SPEEDUP_W8_PATH, dpi=300, bbox_inches="tight")
    print(f"Saved W8A8 speedup plot → {PLOT_SPEEDUP_W8_PATH}")
    plt.show()

    # Print max speedup
    valid_speedups = [s for s in speedup if s is not None]
    if valid_speedups:
        print(f"Maximum speedup W8A8 vs W16A16: {max(valid_speedups):.2f}x")
