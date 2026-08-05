"""
Day 9: Scale test. Ingests ONE concept with a much larger number of frames
(500, standing in for a real video) instead of the 12 used in Week 1's
tests, and measures:
  1. How long ingestion actually takes at this size.
  2. How long a single retrieval query takes (should still be fast --
     that's the whole point of the Macro/Micro hierarchical routing and
     attention thresholding).
  3. The real edge-count reduction from thresholding at this larger scale,
     to compare against Day 4's small-scale 16.7% number.

Uses a throwaway concept name ("ScaleTest") so it doesn't interfere with
your existing letters/digits/apple test data.
"""

import time
from graph_api import GraphIntegrationAPI
from pipeline_demo import run_episode

NUM_FRAMES = 500
CONCEPT = "ScaleTest"


def main():
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j", password="77777777", database="realdata")
    api.verify_connection()
    api.setup_constraints()

    print(f"=== Scale test: ingesting concept '{CONCEPT}' with {NUM_FRAMES} frames ===")
    start = time.time()
    audio_id, concept = run_episode(api, concept=CONCEPT, num_frames=NUM_FRAMES)
    ingestion_seconds = time.time() - start
    print(f"\nIngestion took {ingestion_seconds:.2f} seconds for {NUM_FRAMES} frames.")

    start = time.time()
    top_patch = api.retrieve_visual_patch(audio_id)
    retrieval_seconds = time.time() - start
    print(f"Retrieval took {retrieval_seconds:.4f} seconds.")
    print(f"Top patch returned: {top_patch}")

    edges_created = api.count_attention_edges(CONCEPT)
    reduction_pct = (1 - edges_created / NUM_FRAMES) * 100
    print(f"\nAttention edges created: {edges_created} / {NUM_FRAMES} possible")
    print(f"Edge reduction from thresholding: {reduction_pct:.1f}%")

    print("\n=== SUMMARY (copy this into your report) ===")
    print(f"Frames: {NUM_FRAMES}")
    print(f"Ingestion time: {ingestion_seconds:.2f}s")
    print(f"Retrieval time: {retrieval_seconds:.4f}s")
    print(f"Edges created: {edges_created}/{NUM_FRAMES} ({reduction_pct:.1f}% reduction)")

    api.close()


if __name__ == "__main__":
    main()