"""
Day 3: ingest MULTIPLE concepts (not just one letter) in a single run, and
report aggregate graph stats -- this is the first real test of whether the
schema holds up once more than one concept exists side by side in the graph.

Reuses run_episode() from pipeline_demo.py so the ingestion logic itself
lives in exactly one place.
"""

from graph_api import GraphIntegrationAPI
from pipeline_demo import run_episode, demo_task5_query

# 8-10 concepts to ingest this run. Mix of letters and digits, matching the
# ALPHABET list already defined in mock_upstream_data.py.
CONCEPTS_TO_INGEST = ["A", "B", "C", "D", "E", "1", "2", "3"]


def run_multiple(api: GraphIntegrationAPI, concepts, num_frames=12):
    audio_ids = {}
    for concept in concepts:
        audio_id, _ = run_episode(api, concept=concept, num_frames=num_frames)
        audio_ids[concept] = audio_id
    return audio_ids


if __name__ == "__main__":
    # Same connection details as pipeline_demo.py -- keep these in sync,
    # or better, hardcode your real instance details in both places once
    # and stop touching this line every time.
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j", password="77777777",database="realdata")
    api.verify_connection()
    api.setup_constraints()

    print(f"\n=== Ingesting {len(CONCEPTS_TO_INGEST)} concepts: {CONCEPTS_TO_INGEST} ===")
    audio_ids = run_multiple(api, CONCEPTS_TO_INGEST, num_frames=12)

    print("\n=== Aggregate graph stats after multi-concept ingestion ===")
    stats = api.graph_stats()
    for label, count in sorted(stats.items()):
        print(f"  {label}: {count}")
    total_nodes = sum(stats.values())
    print(f"  TOTAL NODES: {total_nodes}")

    # Quick sanity check against expectations:
    # For N concepts x 12 frames each, expect:
    #   Concept: N
    #   Frame: N * 12
    #   Macro_Visual: N * 12
    #   Micro_Visual: N * 12
    #   Audio_Text: N
    #   Action: N
    n = len(CONCEPTS_TO_INGEST)
    expected = {
        "Concept": n,
        "Frame": n * 12,
        "Macro_Visual": n * 12,
        "Micro_Visual": n * 12,
        "Audio_Text": n,
        "Action": n,
    }
    print("\n=== Expected vs Actual ===")
    for label, exp_count in expected.items():
        actual = stats.get(label, 0)
        status = "OK" if actual == exp_count else "MISMATCH"
        print(f"  {label}: expected={exp_count}, actual={actual}  [{status}]")

    # Spot-check retrieval still works for one of the later concepts, not
    # just the first one -- makes sure ingesting many concepts didn't break
    # retrieval for concepts added later in the loop.
    demo_task5_query(api, audio_ids["D"], "D")

    api.close()