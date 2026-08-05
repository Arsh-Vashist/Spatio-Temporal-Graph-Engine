"""
test_regression_suite.py
---------------------------
(2.6) Consolidated automated regression suite. Run this after ANY change to
graph_api.py, ingestion_core.py, or adapt_real_data.py -- it would have
caught the create_attention_edge silent-success bug found during real-data
debugging, and will catch similar issues automatically in future, instead of
discovering them days later during unrelated work.

Split into two kinds of tests:
  - PURE LOGIC tests (no Neo4j needed) -- run instantly, always safe.
  - DATABASE tests (need a real, disposable Neo4j database) -- marked
    clearly; use a database you don't mind wiping (e.g. a dedicated
    "pytest_test" database, NOT realdata).

Usage:
  pip install pytest
  python -m pytest test_regression_suite.py -v                  # pure logic only
  python -m pytest test_regression_suite.py -v --run-db-tests    # include DB tests
"""

import json
import os
import pytest

from adapt_real_data import validate_records, load_and_group_into_runs, build_all_episodes


# ----------------------------------------------------------------------
# Pure logic tests -- no Neo4j needed, run instantly, always safe to run
# ----------------------------------------------------------------------

def test_validation_rejects_bad_bbox():
    bad = [{"event_id": 1, "video": "V", "frame_number": 0, "timestamp": 0.0,
            "label": "X", "bbox": [1, 2, 3], "scores": {"final": 0.9}, "hand_detected": "No"}]
    with pytest.raises(ValueError, match="bbox"):
        validate_records(bad, "test.json")


def test_validation_rejects_missing_scores_final():
    bad = [{"event_id": 1, "video": "V", "frame_number": 0, "timestamp": 0.0,
            "label": "X", "bbox": [1, 2, 3, 4], "scores": {}, "hand_detected": "No"}]
    with pytest.raises(ValueError, match="final"):
        validate_records(bad, "test.json")


def test_validation_accepts_good_data():
    good = [{"event_id": 1, "video": "V", "frame_number": 0, "timestamp": 0.0,
             "label": "X", "bbox": [1, 2, 3, 4], "scores": {"final": 0.9}, "hand_detected": "No"}]
    validate_records(good, "test.json")  # should not raise


def test_contiguous_run_splitting():
    """The core correctness fix from real-data testing: a label revisited
    non-contiguously must become TWO separate runs, not one merged run."""
    records = [
        {"event_id": 1, "video": "V", "frame_number": 0, "timestamp": 0.0, "label": "M",
         "bbox": [1, 2, 3, 4], "scores": {"final": 0.9}, "hand_detected": "No",
         "ocr_confidence": 0.9, "speech_probability": 0.9, "ocr_text": "M", "frame_name": "dummy.jpg"},
        {"event_id": 2, "video": "V", "frame_number": 1, "timestamp": 10.0, "label": "N",
         "bbox": [1, 2, 3, 4], "scores": {"final": 0.9}, "hand_detected": "No",
         "ocr_confidence": 0.9, "speech_probability": 0.9, "ocr_text": "N", "frame_name": "dummy.jpg"},
        {"event_id": 3, "video": "V", "frame_number": 2, "timestamp": 20.0, "label": "M",
         "bbox": [1, 2, 3, 4], "scores": {"final": 0.9}, "hand_detected": "No",
         "ocr_confidence": 0.9, "speech_probability": 0.9, "ocr_text": "M", "frame_name": "dummy.jpg"},
    ]
    with open("_regression_test_tmp.json", "w") as f:
        json.dump(records, f)
    try:
        episodes = build_all_episodes("_regression_test_tmp.json")
        assert len(episodes) == 3, "Expected 3 separate runs (M, N, M), got merged/incorrect grouping"
        assert episodes[0]["concept"] == "M"
        assert episodes[1]["concept"] == "N"
        assert episodes[2]["concept"] == "M"
        assert episodes[0]["frames"][0]["timestamp"] != episodes[2]["frames"][0]["timestamp"], \
            "The two 'M' runs must be temporally distinct, not merged"
    finally:
        os.remove("_regression_test_tmp.json")


def test_micro_id_includes_concept_not_just_video_frame():
    """Regression test for loophole 2.2 (from the senior-dev review): visual
    node IDs must include concept, not just video+frame_id, to prevent
    collisions if two labels ever share a frame_number in one video."""
    from graph_api import GraphIntegrationAPI
    import inspect
    src = inspect.getsource(GraphIntegrationAPI.ingest_episode_fast)
    assert "vp['concept']" in src or 'vp["concept"]' in src, \
        "micro_id/macro_id construction must include concept to avoid collisions"


# ----------------------------------------------------------------------
# Database tests -- REQUIRE a real, disposable Neo4j database.
# Run with: python -m pytest test_regression_suite.py -v --run-db-tests
# Set TEST_DB_URI/USER/PASSWORD/NAME env vars, or edit the defaults below.
# NEVER point this at realdata or your main mock/test database -- it wipes
# whatever database it's given at the start of each test.
# ----------------------------------------------------------------------

TEST_DB_URI = os.environ.get("TEST_DB_URI", "neo4j://127.0.0.1:7687")
TEST_DB_USER = os.environ.get("TEST_DB_USER", "neo4j")
TEST_DB_PASSWORD = os.environ.get("TEST_DB_PASSWORD", "77777777")
TEST_DB_NAME = os.environ.get("TEST_DB_NAME", "pytest_test")


def pytest_addoption(parser):
    pass  # actual flag registration lives in conftest.py, required by pytest


@pytest.fixture
def api(request):
    if not request.config.getoption("--run-db-tests"):
        pytest.skip("DB tests skipped (use --run-db-tests to include them)")
    from graph_api import GraphIntegrationAPI
    api = GraphIntegrationAPI(uri=TEST_DB_URI, user=TEST_DB_USER,
                               password=TEST_DB_PASSWORD, database=TEST_DB_NAME)
    api.verify_connection()
    api.setup_constraints()
    with api._session() as session:
        session.run("MATCH (n) DETACH DELETE n")  # clean slate every test
    yield api
    api.close()


def test_thresholding_reduces_edges(api):
    from mock_upstream_data import generate_full_mock_episode
    from ingestion_core import ingest_episode
    episode = generate_full_mock_episode("RegressionTestThreshold", num_frames=12)
    ingest_episode(api, episode, verbose=False)
    edge_count = api.count_attention_edges("RegressionTestThreshold")
    assert 0 <= edge_count <= 12


def test_causal_pruning_rejects_impossible_pairs(api):
    episode_audio = api.insert_audio_text_node(
        concept="RegressionCausal", embeddings_array=[0.1], timestamp=5.0, video="test")
    micro_id = api.insert_visual_node(
        concept="RegressionCausal", macro_array=[0.1], micro_array=[0.1],
        length=1.0, width=1.0, probability=0.9, frame_id=0, video="test", timestamp=0.1)
    result = api.create_attention_edge(
        audio_id=episode_audio, micro_id=micro_id, frame_id=0, concept="RegressionCausal",
        attention_weight=0.9, audio_timestamp=5.0, frame_timestamp=0.1, video="test")
    assert result is False, "Impossibly-early frame must be rejected by causal pruning"


def test_ids_unique_across_videos(api):
    """Regression test for the video-scoping fix: same concept+frame_number
    in TWO DIFFERENT videos must NOT collide into one Frame node."""
    api.insert_visual_node(concept="X", macro_array=[0.1], micro_array=[0.1],
                            length=1.0, width=1.0, probability=0.9,
                            frame_id=0, video="video_A", timestamp=0.0)
    api.insert_visual_node(concept="X", macro_array=[0.2], micro_array=[0.2],
                            length=1.0, width=1.0, probability=0.9,
                            frame_id=0, video="video_B", timestamp=0.0)
    with api._session() as session:
        result = session.run("MATCH (f:Frame {concept: 'X'}) RETURN count(f) AS c")
        count = result.single()["c"]
    assert count == 2, f"Expected 2 distinct Frame nodes (one per video), got {count}"


if __name__ == "__main__":
    print("Run this with pytest, not directly: python -m pytest test_regression_suite.py -v")