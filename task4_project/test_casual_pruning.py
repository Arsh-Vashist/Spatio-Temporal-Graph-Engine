"""
Day 5: Prove causal pruning actually works -- an audio event should not be
allowed to attend to a frame that occurs "impossibly early" relative to when
the audio was spoken (see CAUSAL_TOLERANCE_SECONDS in graph_api.py).

Two cases tested:
  1. INVALID: audio_timestamp=5.0, frame_timestamp=0.1 -- the frame occurs
     long before the audio was ever spoken. Must be PRUNED
     (create_attention_edge() returns False).
  2. VALID: audio_timestamp and frame_timestamp close together in time.
     Must be CREATED (create_attention_edge() returns True).

Both cases use attention_weight=0.9 (well above ATTENTION_THRESHOLD) so that
ONLY the causal-pruning logic is being isolated and tested here -- the
separate threshold-pruning logic was already proven in test_thresholding.py
on Day 4. Mixing both would make it unclear which mechanism caused a prune.

Uses two throwaway concept names (CausalTestInvalid, CausalTestValid) so
these test nodes don't interfere with the real A-G/1-3 concepts already in
the graph from earlier days.
"""

from graph_api import GraphIntegrationAPI, CAUSAL_TOLERANCE_SECONDS


def setup_test_node(api, concept, audio_timestamp):
    """
    Creates the minimum nodes needed for create_attention_edge() to have
    something to MATCH against: one Audio_Text node and one Micro_Visual +
    Frame pair. Returns (audio_id, micro_id).
    """
    audio_id = api.insert_audio_text_node(
        concept=concept,
        embeddings_array=[0.1, 0.2, 0.3],
        timestamp=audio_timestamp,
        raw_text=f"Look at this {concept}",
    )
    micro_id = api.insert_visual_node(
        concept=concept,
        macro_array=[0.1, 0.2],
        micro_array=[0.1, 0.2, 0.3, 0.4],
        length=30.0,
        width=20.0,
        probability=0.8,
        frame_id=0,
    )
    return audio_id, micro_id


def test_invalid_causal_pair(api):
    """Audio spoken at t=5.0 should NOT attend to a frame at t=0.1 -- that
    frame occurred long before the audio was ever spoken."""
    concept = "CausalTestInvalid"
    audio_id, micro_id = setup_test_node(api, concept, audio_timestamp=5.0)

    result = api.create_attention_edge(
        audio_id=audio_id,
        micro_id=micro_id,
        frame_id=0,
        concept=concept,
        attention_weight=0.9,   # well above threshold -- isolates causal logic
        audio_timestamp=5.0,
        frame_timestamp=0.1,    # impossibly early relative to the audio
    )
    assert result is False, f"Expected causal pruning to reject this pair, got {result}"
    print("  PASS: invalid pair (audio_ts=5.0, frame_ts=0.1) correctly pruned.")


def test_valid_causal_pair(api):
    """Audio and frame close together in time should be allowed through."""
    concept = "CausalTestValid"
    audio_id, micro_id = setup_test_node(api, concept, audio_timestamp=0.2)

    result = api.create_attention_edge(
        audio_id=audio_id,
        micro_id=micro_id,
        frame_id=0,
        concept=concept,
        attention_weight=0.9,
        audio_timestamp=0.2,
        frame_timestamp=0.25,   # close in time -- valid
    )
    assert result is True, f"Expected valid pair to be created, got {result}"
    print("  PASS: valid pair (audio_ts=0.2, frame_ts=0.25) correctly created.")


if __name__ == "__main__":
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j", password="77777777", database="realdata")
    api.verify_connection()
    api.setup_constraints()

    print(f"CAUSAL_TOLERANCE_SECONDS = {CAUSAL_TOLERANCE_SECONDS}")
    print("\nRunning causal pruning tests...")
    test_invalid_causal_pair(api)
    test_valid_causal_pair(api)

    print("\nAll causal pruning tests passed.")
    api.close()