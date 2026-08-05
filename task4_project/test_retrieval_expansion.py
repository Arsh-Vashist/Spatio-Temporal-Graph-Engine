"""
Day 10: quick manual test of the two new retrieval methods against a
concept you've already ingested (e.g. "A" from Week 1).

Usage:
  python test_retrieval_expansion.py A
"""

import sys
from graph_api import GraphIntegrationAPI


def main(concept):
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j", password="77777777", database="realdata")
    api.verify_connection()

    # Need an audio_id for this concept to test retrieve_top_k_patches
    audio_id_query = "MATCH (a:Audio_Text {concept: $concept}) RETURN a.id AS audio_id LIMIT 1"
    with api.driver.session() as session:
        record = session.run(audio_id_query, concept=concept).single()
        if not record:
            print(f"No Audio_Text node found for concept '{concept}'. Ingest it first.")
            api.close()
            return
        audio_id = record["audio_id"]

    print(f"=== Top-3 patches for concept '{concept}' (audio_id={audio_id}) ===")
    top_k = api.retrieve_top_k_patches(audio_id, k=3)
    for i, patch in enumerate(top_k, 1):
        print(f"  #{i}: {patch}")

    print(f"\n=== Full frame sequence for concept '{concept}' ===")
    frames = api.retrieve_frame_sequence(concept)
    print(f"  {len(frames)} frames returned, in temporal order.")
    print(f"  First 3: {frames[:3]}")
    print(f"  Last 3: {frames[-3:]}")

    # Quick sanity check: is the sequence actually in ascending frame_id order?
    frame_ids = [f["frame_id"] for f in frames]
    is_ordered = frame_ids == sorted(frame_ids)
    print(f"  Correctly ordered: {is_ordered}")

    api.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python test_retrieval_expansion.py <concept>")
        sys.exit(1)
    main(sys.argv[1])