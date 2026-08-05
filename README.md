# Spatio-Temporal Graph Validation & Explainability Engine
### Task 4 & Task 5 — Multimodal Deep Learning for Educational Videos

---

## Overview

This repository contains **Task 4** (a Neo4j knowledge graph connecting audio, visual, text, and
gesture data from educational videos) and **Task 5** (an explainability engine using CAM and
Grad-CAM to prove *why* the system's decisions are correct), built as part of a summer internship
project on multimodal video understanding.

The system ingests real teaching videos, links every "teaching moment" (e.g. a teacher pointing at
the letter "M") across four modalities into a graph database, fuses confidence signals
probabilistically, trains a real image classifier via transfer learning, and generates visual
explanations — all with an emphasis on measured, honestly-reported results rather than assumed
ones.

A full, detailed execution runbook covering every phase of this project (from the very first
node ingested through the final real-data validation) is available in [`report/`](./RunBook).

## Repository Structure

```
.
├── README.md
├── .gitignore
├── task4_project/          # Neo4j knowledge graph -- ingestion, schema, queries
│   ├── graph_api.py         # Core GraphIntegrationAPI class
│   ├── ingestion_core.py    # Shared ingestion logic (mock + real data)
│   ├── adapt_real_data.py   # Real teammate JSON -> internal schema adapter
│   ├── mock_upstream_data.py
│   ├── test_regression_suite.py
│   └── ... (see file for full list)
├── task5_project/          # Explainability engine -- CAM, Grad-CAM, real classifier
│   ├── model.py              # Placeholder LeNet (MNIST)
│   ├── train_real_classifier.py  # Real ResNet-18 transfer learning
│   ├── real_explainability.py    # Grad-CAM + CAM on the real model
│   └── ... (see file for full list)
├── report/                 # Final LaTeX runbook (Overleaf-ready)
│   ├── main.tex
│   ├── part1.tex / part2.tex / part3.tex
│   └── images/               # Screenshots referenced by the report
└── docs/                   # (optional) final compiled PDF, presentation slides
```

## Setup

**Requirements:** Python 3.10+, Neo4j Desktop (Enterprise edition recommended for
multi-database support), PyTorch + torchvision.

```bash
pip install neo4j numpy matplotlib torch torchvision pillow pytest
```

**Neo4j:** create a local instance in Neo4j Desktop, then a dedicated database (e.g. `realdata`)
for real ingested data, kept separate from any test/mock data. Update the connection credentials
in each script's `GraphIntegrationAPI(...)` line to match your local instance.

## Key Capabilities

- Ingests multi-video, multi-modal real data into a contamination-free, video-scoped graph.
- Two independent noise-filtering mechanisms (attention thresholding, causal-temporal pruning),
  each with measured effectiveness.
- A probabilistic knowledge base prototype (Bayesian belief fusion).
- Batched, transactional ingestion (handles ~1000+ records in a handful of database round-trips).
- An automated `pytest` regression suite.
- Grad-CAM and CAM explainability on both a placeholder and a real, transfer-learned classifier.
- An honest, rigorously tested full-scene localization check — including a correctly diagnosed
  finding about the boundaries of a crop-trained classifier's capabilities.

## Running the Core Pipeline

```bash
# Ingest real data
python task4_project/ingest_real_data.py all "<path to real JSON files>"

# Run the automated regression suite
python -m pytest task4_project/test_regression_suite.py -v

# Train the real classifier
python task5_project/train_real_classifier.py <train_folder> <test_folder>

# Full real-data explainability bridge
python task5_project/explain_real_concept.py
```

See `report/` for the complete, phase-by-phase execution guide with explanations of every
technical decision made throughout the project.
