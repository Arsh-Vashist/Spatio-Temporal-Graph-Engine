"""
test_probabilistic_fusion_all.py
-----------------------------------
Runs probabilistic belief fusion across EVERY concept in the "realdata"
database specifically. Connection line below is hardcoded to database="realdata"
so this file cannot accidentally hit the old contaminated default database.
"""

from graph_api import GraphIntegrationAPI


def get_all_concepts(api):
    query = "MATCH (c:Concept) RETURN c.name AS name"
    with api._session() as session:
        return [record["name"] for record in session.run(query)]


def get_audio_id(api, concept):
    # (2.2 fix) was: naive LIMIT 1 query that could arbitrarily pick a
    # concept instance with zero edges. Now uses get_best_audio_id_for_concept(),
    # which picks the instance with the most (and strongest) attention edges.
    return api.get_best_audio_id_for_concept(concept)


def main():
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j",
                               password="77777777", database="realdata")
    api.verify_connection()

    concepts = get_all_concepts(api)
    print(f"Found {len(concepts)} concepts in 'realdata': {concepts}\n")

    total_checked = 0
    total_disagreed = 0

    for concept in concepts:
        audio_id = get_audio_id(api, concept)
        if not audio_id:
            print(f"  [{concept}] skipped -- no Audio_Text node found.")
            continue

        fused_results = api.compute_fused_belief(concept)
        if not fused_results:
            print(f"  [{concept}] skipped -- no ATTENDS_TO_SPATIALLY edges to fuse.")
            continue

        raw_top = api.retrieve_visual_patch(audio_id)
        fused_top = api.retrieve_visual_patch_probabilistic(audio_id)

        if not raw_top or not fused_top:
            print(f"  [{concept}] skipped -- retrieval returned nothing.")
            continue

        total_checked += 1
        disagreed = raw_top["micro_id"] != fused_top["micro_id"]
        total_disagreed += int(disagreed)

        status = "DISAGREE" if disagreed else "agree"
        print(f"  [{concept}] raw_top={raw_top['micro_id']} (w={raw_top['attention_weight']:.3f})  "
              f"fused_top={fused_top['micro_id']} (fused={fused_top['fused_belief']:.3f})  [{status}]")

    print(f"\n=== SUMMARY (copy this into your report) ===")
    print(f"Concepts checked: {total_checked}")
    print(f"Disagreements: {total_disagreed}")
    if total_checked > 0:
        pct = (total_disagreed / total_checked) * 100
        print(f"Disagreement rate: {pct:.1f}%")

    api.close()


if __name__ == "__main__":
    main()