"""
multi_concept_explain.py
---------------------------
Day 7: runs the Task 4 <-> Task 5 bridge (explain_concept, from
explain_prediction.py) across SEVERAL concepts already in your graph --
same principle as Task 4's Day 3 multi-concept test: one working example
could be a fluke, several working examples is evidence.

Edit CONCEPTS_TO_TEST below to match concepts that actually exist in YOUR
Neo4j graph (check with: MATCH (c:Concept) RETURN c.name in Neo4j Browser).
"""

import torch
from graph_api import GraphIntegrationAPI
from model import SimpleLeNet
from explain_prediction import explain_concept

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Adjust this list to match concepts genuinely present in your graph --
# based on earlier sessions, A-G, 1-3, M, apple, and ScaleTest should all exist.
CONCEPTS_TO_TEST = ["M", "S", "A"]  # confirmed to exist in realdata


def main():
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j",
                               password="77777777", database="realdata")
    api.verify_connection()

    model = SimpleLeNet(num_classes=10).to(DEVICE)
    model.load_state_dict(torch.load("simple_lenet.pth", map_location=DEVICE))

    print(f"Testing {len(CONCEPTS_TO_TEST)} concepts: {CONCEPTS_TO_TEST}\n")
    results = []
    for concept in CONCEPTS_TO_TEST:
        filename = explain_concept(api, model, concept)
        results.append((concept, filename))

    print("\n=== SUMMARY (copy into your report) ===")
    ok_count = sum(1 for _, f in results if f)
    for concept, filename in results:
        status = "OK" if filename else "SKIPPED (no data in graph)"
        print(f"  {concept}: {status}")
    print(f"\n{ok_count}/{len(CONCEPTS_TO_TEST)} concepts successfully explained end-to-end.")

    api.close()


if __name__ == "__main__":
    main()