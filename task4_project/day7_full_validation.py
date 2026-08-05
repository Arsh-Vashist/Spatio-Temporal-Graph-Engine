"""
day7_full_validation.py
--------------------------
Day 7 (Part 4, final day): runs BOTH Day 5's bridge (crop-and-classify)
and Day 6's localization check (full-frame, true-label Grad-CAM) across
EVERY real concept in the graph -- not just the 3 spot-checked so far.
Produces one honest coverage summary: how many concepts could be fully
explained, how many were skipped and why, and the average localization
overlap across everything that succeeded.
"""

from graph_api import GraphIntegrationAPI
from real_explainability import load_real_model
from explain_real_concept import explain_real_concept
from day6_localization_check import check_localization

DATABASE = "realdata"


def get_all_concepts(api):
    with api._session() as session:
        result = session.run("MATCH (c:Concept) RETURN c.name AS name ORDER BY c.name")
        return [r["name"] for r in result]


def main():
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j",
                               password="77777777", database=DATABASE)
    api.verify_connection()

    model, classes = load_real_model("real_classifier.pth", "real_classifier_classes.txt")

    concepts = get_all_concepts(api)
    print(f"Found {len(concepts)} concepts to validate: {concepts}\n")

    bridge_results = {}
    localization_results = {}

    for concept in concepts:
        bridge_out = explain_real_concept(api, model, classes, concept)
        bridge_results[concept] = "OK" if bridge_out else "SKIPPED"

        overlap = check_localization(api, model, classes, concept)
        localization_results[concept] = overlap

    print("\n" + "=" * 60)
    print("FINAL SUMMARY -- Part 4 coverage across all real concepts")
    print("=" * 60)

    bridge_ok = sum(1 for v in bridge_results.values() if v == "OK")
    print(f"\nDay 5 bridge (crop + classify): {bridge_ok}/{len(concepts)} concepts explained successfully")
    for concept, status in bridge_results.items():
        if status != "OK":
            print(f"  SKIPPED: {concept}")

    valid_overlaps = {c: o for c, o in localization_results.items() if o is not None}
    print(f"\nDay 6 localization check: {len(valid_overlaps)}/{len(concepts)} concepts evaluated")
    if valid_overlaps:
        avg_overlap = sum(valid_overlaps.values()) / len(valid_overlaps)
        print(f"  Average overlap: {avg_overlap:.3f}")
        low = {c: o for c, o in valid_overlaps.items() if o < 0.3}
        high = {c: o for c, o in valid_overlaps.items() if o > 0.7}
        print(f"  Concepts with LOW overlap (<0.3, model looked elsewhere): {low}")
        print(f"  Concepts with HIGH overlap (>0.7, model looked at the right spot): {high}")

    print(f"\nNote: some concepts were excluded from classifier training entirely "
          f"(the 6 singleton classes from Day 2/3 -- F, O, P, Q, T, Y) -- these will "
          f"correctly show as skipped/unavailable above, not as errors.")

    api.close()


if __name__ == "__main__":
    main()