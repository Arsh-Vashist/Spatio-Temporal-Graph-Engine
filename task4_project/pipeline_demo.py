"""
Runs the full Task 4 loop against MOCK data standing in for Tasks 0-3:

  1. Generate a mock "episode" for a concept (e.g. the letter 'A')
  2. Ingest it: visual patches, audio-text, action trajectory
  3. Link frames temporally (causal ordering)
  4. Create attention edges (thresholded + causally pruned)
  5. Run the exact retrieval query Task 5 will run

Requires a running Neo4j instance. Easiest local options:
  - Neo4j Desktop (GUI): create a local DBMS, start it, note the bolt URI/password
  - Docker: docker run -p7474:7474 -p7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:5

Then just run:  python pipeline_demo.py
"""

from mock_upstream_data import generate_full_mock_episode
from graph_api import GraphIntegrationAPI, ATTENTION_THRESHOLD
from ingestion_core import ingest_episode


def run_episode(api: GraphIntegrationAPI, concept: str, num_frames: int = 10):
    """
    Generates a mock episode and ingests it via the SHARED ingest_episode()
    function (ingestion_core.py) -- the same function import_from_json.py
    uses for real teammate data. This guarantees mock and real ingestion
    can never silently drift apart.
    """
    episode = generate_full_mock_episode(concept, num_frames=num_frames)
    return ingest_episode(api, episode)


def demo_task5_query(api: GraphIntegrationAPI, audio_id: str, concept: str):
    print(f"\n=== Task 5 style query: 'what was the AI looking at for {audio_id}?' ===")
    patch = api.retrieve_visual_patch(audio_id)
    action = api.retrieve_action_for_concept(concept)
    if patch:
        print(f"  Highest-attention visual patch: {patch}")
    else:
        print("  No patch cleared the attention threshold for this audio event.")
    if action:
        print(f"  Associated drawing trajectory: {len(action['xy_coordinates'])} (x,y) points "
              f"from action node {action['action_id']}")


if __name__ == "__main__":
    api = GraphIntegrationAPI(uri="bolt://localhost:7687", user="neo4j", password="77777777", database="realdata")
    api.verify_connection()
    api.setup_constraints()

    audio_id, concept = run_episode(api, concept="A", num_frames=12)
    demo_task5_query(api, audio_id, concept)

    print("\n=== Graph stats ===")
    print(api.graph_stats())

    api.close()