"""
ingest_real_data.py
----------------------
Runs the real-data adapter (adapt_real_data.py) through the actual Neo4j
ingestion pipeline (graph_api.py + ingestion_core.py) -- the exact same
path your mock data has been using all along.

Usage:
  python ingest_real_data.py one path/to/ALPHA_001_localized.json
  python ingest_real_data.py all path/to/folder_with_all_12_files/
"""

import sys
import os
from graph_api import GraphIntegrationAPI
from ingestion_core import ingest_episode
from adapt_real_data import build_all_episodes


def ingest_file(api, filepath):
    print(f"\n{'='*60}\nProcessing: {filepath}\n{'='*60}")
    episodes = build_all_episodes(filepath)
    print(f"Found {len(episodes)} unique concept(s) in this file.")
    for ep in episodes:
        ingest_episode(api, ep)
    return len(episodes)


def main():
    if len(sys.argv) != 3:
        print("Usage:")
        print("  python ingest_real_data.py one path/to/file.json")
        print("  python ingest_real_data.py all path/to/folder/")
        sys.exit(1)

    mode, path = sys.argv[1], sys.argv[2]

    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j",
                               password="77777777", database="realdata")
    api.verify_connection()
    api.setup_constraints()

    total_concepts = 0
    if mode == "one":
        total_concepts += ingest_file(api, path)
    elif mode == "all":
        json_files = sorted(f for f in os.listdir(path) if f.endswith(".json"))
        print(f"Found {len(json_files)} JSON files in {path}: {json_files}")
        for filename in json_files:
            total_concepts += ingest_file(api, os.path.join(path, filename))
    else:
        print(f"Unknown mode: {mode}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"DONE. Ingested {total_concepts} total concept-episodes.")
    print(f"{'='*60}")

    api.close()


if __name__ == "__main__":
    main()