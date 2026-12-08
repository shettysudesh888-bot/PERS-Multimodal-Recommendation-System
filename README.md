# PERS — Personalized Education Recommendation System

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)

A multimodal deep learning recommendation platform for personalized course discovery, implementing and benchmarking three neural architectures—**MMGCN**, **Multimodal Transformer**, and **Multimodal NCF**—paired with a FastAPI inference service and interactive web dashboard.

---

## Table of Contents

- [Project Overview & Objectives](#project-overview--objectives)
- [Key Features](#key-features)
- [System Architecture & Workflow](#system-architecture--workflow)
- [Model Architectures](#model-architectures)
- [Dataset Overview & Privacy Notice](#dataset-overview--privacy-notice)
- [Verified Evaluation Results](#verified-evaluation-results)
- [Repository Structure](#repository-structure)
- [Installation & Execution](#installation--execution)
- [API Reference](#api-reference)
- [Author](#author)

---

## Project Overview & Objectives

Online learning platforms face severe cold-start and sparse-interaction challenges when matching learners to relevant courses. **PERS** addresses this by combining collaborative student-course interaction signals with course-level multimodal content representations (text, audio, and video).

**Core Objectives:**
1. **Multimodal Representation Learning**: Fuse 384-dim text embeddings, 512-dim audio features, and 512-dim video features into unified course representations.
2. **Comparative Architecture Benchmarking**: Evaluate Graph Convolutional (**MMGCN**), Cross-Modal Attention (**Multimodal Transformer**), and Dual-Stream Collaborative Filtering (**Multimodal NCF**) models under identical train/validation/test splits and Top-5 ranking protocols.
3. **End-to-End Inference Serving**: Expose trained PyTorch checkpoints through a RESTful FastAPI backend and a responsive browser dashboard for real-time recommendation exploration.

---

## Key Features

- **Three Distinct Neural Recommenders**: Side-by-side implementation of graph-based message passing, sequence self-attention, and NeuMF collaborative filtering.
- **Controlled & Fair Benchmarking**: All models share the exact same 24,000 / 3,000 / 3,000 split, class-weighted `BCEWithLogitsLoss` (`pos_weight = 0.1426`), and training-interaction exclusion during Top-5 ranking.
- **Standardized Preprocessing & Early Stopping**: Includes corrected training pipelines (`train_*_corrected.py`) applying L2-normalization across audio/video modalities and validation-loss early stopping.
- **Interactive Web Dashboard**: FastAPI + vanilla HTML/CSS/JS single-page application supporting student profile inspection, per-model Top-K recommendations, course catalog search/filtering, media streaming, and metric visualizations.

---

## System Architecture & Workflow

```text
┌───────────────────────────────────────────────────────────────────────────┐
│                      Frontend SPA (HTML5 / CSS3 / JS)                     │
│     Dashboard  │  Recommendations  │  Model Comparison  │  Catalog        │
├───────────────────────────────────────────────────────────────────────────┤
│                        FastAPI Backend (backend/app.py)                   │
│   /api/students  │  /api/courses  │  /api/recommendations  │  /api/media  │
├───────────────────────────────────────────────────────────────────────────┤
│               PyTorch Inference Engine (backend/inference.py)             │
│           MMGCN   │   Multimodal Transformer   │   Multimodal NCF         │
├───────────────────────────────────────────────────────────────────────────┤
│              Data & Modality Layer (Private / Excluded from Git)          │
│     students.csv  │  courses.csv  │  interactions.csv  │  features/*.npy  │
└───────────────────────────────────────────────────────────────────────────┘
```

### Recommendation Workflow
1. **Data & Index Validation**: `DataLoader` verifies contiguous zero-based `student_idx` (`0–999`) and `course_idx` (`0–499`) mappings across all interaction splits.
2. **Feature Loading**: Loads pre-extracted `float32` NumPy arrays for text, audio, video, and fused multimodal course representations.
3. **Model Scoring**: Given a target student, the selected PyTorch model computes interaction logits across all 500 candidate courses in `torch.no_grad()` mode and applies a sigmoid activation.
4. **Filtering & Ranking**: Previously recorded training interactions are masked out (`-inf`), and remaining courses are sorted in descending order to return the Top-K recommendations.

---

## Model Architectures

### 1. MMGCN (`models/mmgcn.py`)
- **Graph Construction**: Builds a single global symmetric normalized adjacency matrix ($\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$) over all positive training interactions (1,000 student nodes + 500 course nodes = 1,500 nodes).
- **Feature Projection & Message Passing**: Projects 1,408-dim multimodal course features (`1408 → 512 → 128`) and combines them with trainable student embeddings (`1000 → 128`). Two sparse GCN layers (`gcn1`, `gcn2` with `LeakyReLU`) propagate neighborhood signals across the bipartite graph.
- **Prediction Head**: Concatenates refined student and course embeddings (`256 → 128 → 1`) to predict the interaction logit.

### 2. Multimodal Transformer (`models/multimodal_transformer.py`)
- **Modality Tokenization**: Independently projects Text (`384 → 128`), Audio (`512 → 128`), and Video (`512 → 128`) features alongside trainable Student embeddings (`1000 → 128`) into a common `d_model = 128` latent space.
- **Cross-Modal Self-Attention**: Forms a 4-token sequence `[STUDENT, TEXT, AUDIO, VIDEO]` enriched with learnable modality-type embeddings (`nn.Embedding(4, 128)`), processed by a 2-layer `TransformerEncoder` (`nhead = 4`, `dim_feedforward = 512`, `dropout = 0.1`).
- **Prediction Head**: Extracts the contextualized `[STUDENT]` token and passes it through a `GELU` MLP (`128 → 128 → 1`).

### 3. Multimodal NCF (`models/ncf.py`)
- **Hybrid Course Representation**: Fuses learnable collaborative course embeddings (`500 → 128`) with projected multimodal course features (`1408 → 128`) via element-wise addition.
- **Dual-Stream NeuMF**:
  - **GMF Branch**: Element-wise product of student and fused course embeddings (`128-dim`).
  - **MLP Branch**: Concatenated student and fused course embeddings passed through `256 → 128 → 64` (`ReLU`, `Dropout(0.2)`).
- **Prediction Head**: Concatenates GMF and MLP outputs (`192 → 64 → 1`) to produce the final interaction logit.

---

## Dataset Overview & Privacy Notice

> **Dataset Privacy Statement:**  
> The dataset used in this project was **independently developed by Sudesh S Shetty for academic and research purposes and is not publicly available**. To protect data privacy and intellectual property, the original CSV files (`data/`), multimedia assets (`audio/`, `videos/`, `scripts/`), extracted feature arrays (`features/`), and internal research audit logs (`results/`, `MASTER_RESEARCH_SOURCE.md`) are intentionally excluded from this GitHub repository via `.gitignore`.

### Verified Dataset Characteristics
- **Students**: 1,000 student profiles (`students.csv`, 8 columns; age range 18–30).
- **Courses**: 500 courses across 11 technical domains (`courses.csv`, 9 columns; 500 course scripts, 500 audio tracks, and 490 video files).
- **Interactions**: 30,000 student-course interactions (`interactions.csv`) partitioned into non-overlapping splits:
  - **Train**: 24,000 rows (`21,005` positive / `2,995` negative)
  - **Validation**: 3,000 rows (`2,671` positive / `329` negative)
  - **Test**: 3,000 rows (`2,612` positive / `388` negative)
- **Multimodal Feature Dimensions (`float32`)**:
  - Text Embeddings: `(500, 384)`
  - Audio Features: `(500, 512)`
  - Video Features: `(500, 512)`
  - Fused Multimodal Vector: `(500, 1408)` ($384 + 512 + 512$)

---

## Verified Evaluation Results

All models were evaluated on the held-out **3,000-interaction test set** and ranked across all **500 candidate courses** (excluding training interactions) for test users with at least one positive interaction (`K = 5`). Metrics below are sourced directly from `all_models_corrected_comparison.csv`.

**Shared Experimental Setup:** `Adam` optimizer (`lr = 1e-3`, `weight_decay = 1e-5`), `batch_size = 512`, `BCEWithLogitsLoss` with training-only class weight (`pos_weight = 0.1426`), `seed = 42`, and `K = 5` candidate-wide ranking with training-interaction masking.

### Classification Performance (Test Set, Threshold = 0.5)

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| **MMGCN (Original)** | 77.73% | **93.47%** | 80.02% | 86.22% |
| **MMGCN (Corrected)** | 77.80% | 93.44% | 80.13% | 86.27% |
| **Multimodal Transformer (Original)** | **87.07%** | 87.07% | **100.00%** | **93.09%** |
| **Multimodal Transformer (Corrected)** | 73.60% | 92.36% | 75.96% | 83.36% |
| **Multimodal NCF (Original)** | 76.13% | 89.30% | 82.47% | 85.75% |
| **Multimodal NCF (Corrected)** | 58.07% | 90.01% | 58.31% | 70.77% |

### Top-5 Recommendation Ranking Performance

| Model | Precision@5 | Recall@5 | NDCG@5 | Hit Rate@5 |
|---|---:|---:|---:|---:|
| **MMGCN (Original)** | **1.12%** | **2.02%** | **1.66%** | **5.61%** |
| **MMGCN (Corrected)** | 1.04% | 1.95% | 1.55% | 5.21% |
| **Multimodal Transformer (Original)** | 0.60% | 1.20% | 0.88% | 3.01% |
| **Multimodal Transformer (Corrected)** | 1.02% | 1.92% | 1.55% | 5.11% |
| **Multimodal NCF (Original)** | 0.62% | 1.20% | 0.96% | 3.11% |
| **Multimodal NCF (Corrected)** | 0.76% | 1.32% | 1.04% | 3.81% |
| *Popularity Baseline* | 0.94% | 1.70% | 1.52% | 4.61% |
| *Random Baseline* | 0.52% | 0.94% | 0.74% | 2.61% |

**Key Findings:**
- **Positive-class collapse in Original Transformer**: The Original Multimodal Transformer's `87.07%` classification accuracy and `100.00%` recall reflect positive-class collapse—predicting every test instance as positive (matching the `87.07%` positive class base rate)—and should not be interpreted as strong recommendation performance (`NDCG@5: 0.88%`, `Hit Rate@5: 3.01%`).
- **Top-5 ranking leader**: Under the evaluated Top-5 ranking protocol, **MMGCN** achieved the highest ranking metrics (`NDCG@5: 1.66%` / `1.55%`, `Hit Rate@5: 5.61%` / `5.21%`), outperforming the Popularity (`NDCG@5: 1.52%`) and Random (`NDCG@5: 0.74%`) baselines.
- **Corrected training runs**: Under the corrected training pipeline (which applies L2-normalization to audio/video features and validation-loss early stopping), the **Corrected Transformer** did not exhibit positive-class collapse and achieved higher Top-5 ranking metrics (`NDCG@5: 1.55%`, `Hit Rate@5: 5.11%`) than the original run, while **Multimodal NCF (Corrected)** showed higher Top-5 ranking metrics (`NDCG@5: 1.04%`, `Hit Rate@5: 3.81%`) alongside lower classification accuracy (`58.07%`) at the `0.5` threshold.

---

## Repository Structure

```text
PERS-Multimodal-Recommendation-System/
├── backend/
│   ├── app.py                        # FastAPI REST server & static frontend mount
│   ├── data_loader.py                # CSV/NPY validation, caching, & lookups
│   └── inference.py                  # PyTorch checkpoint loader & scoring engine
├── frontend/
│   ├── index.html                    # Single-page dashboard UI
│   ├── style.css                     # Dashboard styling
│   └── app.js                        # Frontend state & API integration
├── models/
│   ├── mmgcn.py                      # MMGCN architecture
│   ├── multimodal_transformer.py     # Multimodal Transformer architecture
│   └── ncf.py                        # Multimodal NCF architecture
├── train_mmgcn_corrected.py          # Corrected MMGCN training pipeline
├── train_transformer_corrected.py    # Corrected Transformer training pipeline
├── train_ncf_corrected.py            # Corrected NCF training pipeline
├── evaluate_all_models.py            # Unified evaluation for original checkpoints
├── evaluate_corrected_models.py      # Comprehensive original vs. corrected evaluation
├── all_models_comparison.csv         # Original benchmark comparison results
├── all_models_corrected_comparison.csv # Corrected & baseline comparison results
├── requirements.txt                  # Python dependencies
├── data/                             # [Private / Gitignored] CSV catalogs & splits
├── features/                         # [Private / Gitignored] Extracted .npy embeddings
├── audio/, videos/, scripts/         # [Private / Gitignored] Raw multimodal assets
└── README.md
```

---

## Installation & Execution

### 1. Clone the Repository
```bash
git clone https://github.com/shettysudesh888-bot/PERS-Multimodal-Recommendation-System.git
cd PERS-Multimodal-Recommendation-System
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Model Evaluation *(requires local dataset & feature files)*
```bash
python evaluate_all_models.py
# Or run the full original vs. corrected benchmark:
python evaluate_corrected_models.py
```

### 4. Launch the Web Application *(requires local dataset, features, & checkpoints)*
```bash
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```
Open **http://localhost:8000** in your browser.  
If hosting `frontend/` separately, set `window.PERS_API_BASE_URL` before `app.js` loads and configure allowed origins via the `PERS_FRONTEND_ORIGINS` environment variable.

> **Note:** Because `data/` and `features/` are excluded from GitHub, running the evaluation scripts or FastAPI server from a fresh clone without those local directories will raise a missing-file `DataValidationError`.

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | `GET` | Service status, loaded models, and catalog counts |
| `/api/students` | `GET` | List all student records |
| `/api/students/{student_id}` | `GET` | Student profile and interaction summary |
| `/api/courses` | `GET` | List courses (`search`, `category`, `difficulty` filters) |
| `/api/courses/{course_id}` | `GET` | Course metadata and available media URLs |
| `/api/recommendations/{student_id}` | `GET` | Top-K recommendations (`model`, `top_k`, `filter_interacted`) |
| `/api/model-comparison` | `GET` | Evaluation metrics across all benchmarked models |
| `/api/media/{media_type}/{filename}` | `GET` | Stream course `audio`, `video`, or `script` assets |

---

## Author

**Sudesh S Shetty**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/sudesh-s-shetty-061838319/)

- GitHub: [@shettysudesh888-bot](https://github.com/shettysudesh888-bot)
- Repository: [PERS-Multimodal-Recommendation-System](https://github.com/shettysudesh888-bot/PERS-Multimodal-Recommendation-System)

---

## Usage Notice

This project was developed for academic and research purposes.
