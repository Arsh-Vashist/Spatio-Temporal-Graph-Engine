"""
verify_pipeline.py
---------------------
(3.3 + 3.4 combined, since 3.4's data-quality checks are exactly what a
"verify everything" script should include -- they're the same concern.)

Runs a complete health check of the whole pipeline in one command:
  1. Node/edge count sanity check
  2. Data quality checks (3.4) -- proactively finds issues instead of
     discovering them reactively during unrelated debugging (exactly what
     happened during the earlier real-data investigation)
  3. Probabilistic fusion check
  4. Task 4 <-> Task 5 bridge check

Ends with ONE clear PASS/FAIL summary, replacing the many separate manual
steps used during debugging sessions so far.

Usage: python verify_pipeline.py
"""

import torch
from graph_api import GraphIntegrationAPI
from model import SimpleLeNet
from explain_prediction import explain_concept

DATABASE = "realdata"
KNOWN_GOOD_CONCEPTS = ["M", "S", "A"]  # update if your known-good set changes


def check_node_counts(api):
    print("\n--- 1. Node/edge counts ---")
    with api._session() as session:
        counts = {}
        for label, query in [
            ("Concept", "MATCH (c:Concept) RETURN count(c) AS n"),
            ("Micro_Visual", "MATCH (m:Micro_Visual) RETURN count(m) AS n"),
            ("Audio_Text", "MATCH (a:Audio_Text) RETURN count(a) AS n"),
            ("ATTENDS_TO_SPATIALLY", "MATCH ()-[r:ATTENDS_TO_SPATIALLY]->() RETURN count(r) AS n"),
        ]:
            n = session.run(query).single()["n"]
            counts[label] = n
            print(f"  {label}: {n}")
    ok = all(n > 0 for n in counts.values())
    if not ok:
        print("  FAIL: at least one node/edge type is zero -- ingestion may not have completed.")
    return ok


def check_data_quality(api):
    """(3.4) Proactive data-quality checks -- exactly the kind of query set
    that would have caught the real-data debugging issue earlier, before it
    showed up as a confusing downstream symptom."""
    print("\n--- 2. Data quality checks ---")
    problems = []
    with api._session() as session:
        # (a) Audio_Text instances with ZERO attention edges -- these will
        # silently fail retrieval unless get_best_audio_id_for_concept() is
        # used instead of a naive pick.
        result = session.run("""
            MATCH (a:Audio_Text)
            OPTIONAL MATCH (a)-[r:ATTENDS_TO_SPATIALLY]->()
            WITH a.id AS audio_id, a.concept AS concept, count(r) AS edges
            WHERE edges = 0
            RETURN audio_id, concept
        """)
        zero_edge = [(r["audio_id"], r["concept"]) for r in result]
        if zero_edge:
            problems.append(f"{len(zero_edge)} Audio_Text instance(s) with ZERO attention edges "
                             f"(sample: {zero_edge[:5]})")

        # (b) Action nodes where no hand was ever detected (the adapter's
        # fallback single dummy point at (0,0) was used) -- not an error,
        # but worth knowing how often it happens.
        result = session.run("""
            MATCH (act:Action)
            WHERE size(act.x_coords) = 1 AND act.x_coords[0] = 0.0 AND act.y_coords[0] = 0.0
            RETURN act.video AS video, act.concept AS concept
        """)
        no_hand = [(r["video"], r["concept"]) for r in result]
        if no_hand:
            problems.append(f"{len(no_hand)} instance(s) with no hand ever detected "
                             f"(fallback point used) -- informational, not an error "
                             f"(sample: {no_hand[:5]})")

        # (c) Concepts with unusually low average confidence -- might
        # indicate a genuinely harder video, or a data problem worth a
        # closer look.
        result = session.run("""
            MATCH (a:Audio_Text)-[r:ATTENDS_TO_SPATIALLY]->()
            WITH a.concept AS concept, avg(r.weight) AS avg_weight
            WHERE avg_weight < 0.3
            RETURN concept, avg_weight
            ORDER BY avg_weight
        """)
        low_conf = [(r["concept"], round(r["avg_weight"], 3)) for r in result]
        if low_conf:
            problems.append(f"{len(low_conf)} concept(s) with unusually low average confidence "
                             f"(<0.3): {low_conf[:5]}")

    if problems:
        for p in problems:
            print(f"  WARNING: {p}")
    else:
        print("  No data quality issues found.")
    return problems  # informational -- does not gate overall pass/fail


def check_fusion(api):
    print("\n--- 3. Probabilistic fusion check ---")
    with api._session() as session:
        concepts = [r["name"] for r in session.run("MATCH (c:Concept) RETURN c.name AS name")]

    checked, disagreed = 0, 0
    for concept in concepts:
        fused = api.compute_fused_belief(concept)
        if not fused:
            continue
        audio_id = api.get_best_audio_id_for_concept(concept)
        if not audio_id:
            continue
        raw = api.retrieve_visual_patch(audio_id)
        fused_top = api.retrieve_visual_patch_probabilistic(audio_id)
        if not raw or not fused_top:
            continue
        checked += 1
        if raw["micro_id"] != fused_top["micro_id"]:
            disagreed += 1

    print(f"  Concepts checked: {checked} / {len(concepts)}, disagreements: {disagreed}")
    ok = checked > 0
    if not ok:
        print("  FAIL: zero concepts could be evaluated -- check ingestion or edge data.")
    return ok


def check_bridge():
    print("\n--- 4. Task 4 <-> Task 5 bridge check ---")
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j",
                               password="77777777", database=DATABASE)
    model = SimpleLeNet(num_classes=10)
    model.load_state_dict(torch.load("simple_lenet.pth"))

    ok_count = 0
    for concept in KNOWN_GOOD_CONCEPTS:
        result = explain_concept(api, model, concept)
        if result:
            ok_count += 1
    api.close()

    print(f"  {ok_count}/{len(KNOWN_GOOD_CONCEPTS)} concepts explained successfully.")
    return ok_count == len(KNOWN_GOOD_CONCEPTS)


def main():
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j",
                               password="77777777", database=DATABASE)
    api.verify_connection()

    results = {}
    results["node_counts"] = check_node_counts(api)
    check_data_quality(api)  # informational only, doesn't gate pass/fail
    results["fusion"] = check_fusion(api)
    api.close()

    results["bridge"] = check_bridge()

    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    for name, ok in results.items():
        print(f"  {name}: {'PASS' if ok else 'FAIL'}")

    overall = all(results.values())
    print(f"\nOVERALL: {'ALL CHECKS PASSED' if overall else 'SOME CHECKS FAILED -- see above'}")


if __name__ == "__main__":
    main()