"""
HOW TO RUN THIS (two separate runs, with a manual edit in between):

  1. Open graph_api.py, find the line near the top:
         ATTENTION_THRESHOLD = 0.15
     Change it to:
         ATTENTION_THRESHOLD = 0.0
     Save. Then run:
         python test_thresholding.py F

  2. Open graph_api.py again, change it BACK to:
         ATTENTION_THRESHOLD = 0.15
     Save. Then run:
         python test_thresholding.py G

Each run uses a NEW, never-before-used concept letter (F, then G) so the
edge count measured is isolated to that run only -- not mixed with edges
from earlier days' testing (A-E, 1-3, B, etc. are already in your graph).
"""

import sys
from graph_api import GraphIntegrationAPI, ATTENTION_THRESHOLD
from pipeline_demo import run_episode


def main(concept):
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j", password="77777777", database="realdata")
    api.verify_connection()
    api.setup_constraints()

    run_episode(api, concept=concept, num_frames=12)
    edge_count = api.count_attention_edges(concept)

    print(f"\n=== THRESHOLDING TEST RESULT ===")
    print(f"Concept: {concept}")
    print(f"ATTENTION_THRESHOLD currently set to: {ATTENTION_THRESHOLD}")
    print(f"ATTENDS_TO_SPATIALLY edges created: {edge_count} / 12 possible")

    api.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python test_thresholding.py <concept_letter>")
        print("Example: python test_thresholding.py F")
        sys.exit(1)
    main(sys.argv[1])