"""
Day 12: generates 2 charts for your final report, using REAL measured
numbers:
  - Day 4: 12 frames, threshold=0.0 -> 12/12 edges; threshold=0.15 -> 10/12
  - Day 9: 500 frames, threshold=0.15 (+causal pruning) -> 199/500 edges,
    ingestion took 26.76s

Day 1-5's original runs were never explicitly timed, so this script also
does ONE fresh 12-frame timing run here, for a fair, real, apples-to-apples
comparison against Day 9's 500-frame timing (rather than guessing what the
12-frame time "probably" was).

Saves both charts as PNG files into report_assets/.
"""

import time
import os
import matplotlib.pyplot as plt
from graph_api import GraphIntegrationAPI
from pipeline_demo import run_episode

OUTPUT_DIR = "report_assets"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Real number from your actual Day 9 terminal output -- not re-measured here
# since ScaleTest is already ingested; re-running would double-count it.
DAY9_INGESTION_SECONDS = 26.76


def measure_small_scale_ingestion(api):
    """Fresh timing run at 12 frames, using a new throwaway concept, so this
    is directly comparable to Day 9's 500-frame timing."""
    start = time.time()
    run_episode(api, concept="ChartTestSmall", num_frames=12)
    return time.time() - start


def chart_edges_vs_threshold():
    labels = ["12 frames\nthreshold=0.0", "12 frames\nthreshold=0.15", "500 frames\nthreshold=0.15"]
    edges = [12, 10, 199]
    possible = [12, 12, 500]
    reduction_pct = [0, 16.7, 60.2]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, edges, color=["#888888", "#4C72B0", "#DD8452"])
    for bar, p, r in zip(bars, possible, reduction_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                 f"{int(bar.get_height())}/{p}\n({r}% reduced)", ha="center", fontsize=9)
    ax.set_ylabel("Attention edges created")
    ax.set_title("Effect of Thresholding + Causal Pruning on Edge Count")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "edges_vs_threshold.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def chart_ingestion_time_vs_scale(small_time, large_time):
    labels = ["12 frames", "500 frames"]
    times = [small_time, large_time]

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, times, color=["#4C72B0", "#DD8452"])
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(times) * 0.02,
                 f"{t:.2f}s", ha="center", fontsize=10)
    ax.set_ylabel("Ingestion time (seconds)")
    ax.set_title("Ingestion Time vs. Scale")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "ingestion_time_vs_scale.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


if __name__ == "__main__":
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j", password="77777777", database="realdata")
    api.verify_connection()
    api.setup_constraints()

    print("Measuring fresh small-scale (12-frame) ingestion time for fair comparison...")
    small_time = measure_small_scale_ingestion(api)
    print(f"Small-scale ingestion took {small_time:.2f}s")

    chart_edges_vs_threshold()
    chart_ingestion_time_vs_scale(small_time, DAY9_INGESTION_SECONDS)

    api.close()
    print(f"\nBoth charts saved in ./{OUTPUT_DIR}/ -- ready to include in your report.")