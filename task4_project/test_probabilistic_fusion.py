"""
Demo/test for the probabilistic knowledge base prototype
(compute_fused_belief in graph_api.py). Run this AFTER you've already
ingested at least one concept (e.g. via pipeline_demo.py) so there's real
occurrence_probability + attention_weight data to fuse.

Usage:
  python test_probabilistic_fusion.py <concept_already_in_graph>
  Example: python test_probabilistic_fusion.py A
"""

import sys
from graph_api import GraphIntegrationAPI


def main(concept):
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j", password="77777777", database="realdata")
    api.verify_connection()

    print(f"\n=== Computing fused belief for concept '{concept}' ===")
    results = api.compute_fused_belief(concept)
    if not results:
        print(f"No ATTENDS_TO_SPATIALLY edges found for concept '{concept}'.")
        print("Did you ingest this concept first (e.g. via pipeline_demo.py)?")
        api.close()
        return

    print(f"{'micro_id':<15} {'fused_belief':>15}")
    for micro_id, fused in sorted(results, key=lambda x: -x[1]):
        print(f"{micro_id:<15} {fused:>15.4f}")

    print("\n=== Comparing top pick: raw attention vs fused belief ===")
    # Find the audio_id for this concept to run both retrieval styles
    audio_id_query = """
    MATCH (a:Audio_Text {concept: $concept}) RETURN a.id AS audio_id LIMIT 1
    """
    with api.driver.session() as session:
        record = session.run(audio_id_query, concept=concept).single()
        audio_id = record["audio_id"]

    raw_top = api.retrieve_visual_patch(audio_id)
    fused_top = api.retrieve_visual_patch_probabilistic(audio_id)

    print(f"Top by raw attention_weight:  {raw_top}")
    print(f"Top by fused_belief:          {fused_top}")

    if raw_top and fused_top and raw_top["micro_id"] != fused_top["micro_id"]:
        print("\n>> NOTE: the two methods disagree on the top pick for this concept.")
        print(">> This means combining visual confidence + audio attention changed")
        print(">> the outcome versus attention alone -- worth discussing with mentor")
        print(">> as a concrete example of why probabilistic fusion matters.")
    else:
        print("\n>> Both methods agree on the top pick for this concept.")

    api.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python test_probabilistic_fusion.py <concept>")
        sys.exit(1)
    main(sys.argv[1])