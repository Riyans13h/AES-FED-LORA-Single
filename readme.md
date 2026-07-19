# AES-FedLoRA

**Adaptive Early Stopping Federated Low-Rank Adaptation for Sustainable Large Language Models**

[![Repo](https://img.shields.io/badge/GitHub-AES--FED--LORA--Single-blue?logo=github)](https://github.com/Riyans13h/AES-FED-LORA-Single)

A federated fine-tuning framework that combines LoRA-based parameter-efficient adaptation, per-client adaptive early stopping, asynchronous first-K coordinate-wise **median** aggregation, and post-aggregation SVD denoising — with an integrated CodeCarbon-based sustainability tracking layer.

This repository implements the system described in the accompanying paper, *AES-FedLoRA: Adaptive Early Stopping Federated Low-Rank Adaptation for Sustainable Large Language Models*.

---

## 1. Overview

Conventional federated fine-tuning wastes computation by running every client for a fixed number of local epochs regardless of convergence, and wastes server time by waiting synchronously for every client before aggregating. AES-FedLoRA addresses both problems while explicitly tracking the energy and carbon cost of training:

- **LoRA adaptation** — only low-rank adapter matrices are trained and transmitted; the pretrained backbone stays frozen.
- **Adaptive early stopping** — each client stops local training independently once validation loss improvement falls below a threshold for `p` consecutive epochs, instead of always running a fixed number of epochs.
- **Asynchronous first-K median aggregation** — the server aggregates as soon as the first `K` (of `N`) client updates arrive, using a **coordinate-wise median**, rather than waiting for all clients or using a weighted average. This gives robustness to outlier/unrepresentative client updates.
- **Staleness exclusion** — clients whose predicted training time exceeds `T_max = 2 × average client training time` are excluded from the current round rather than being down-weighted, keeping the aggregation buffer free of badly stale updates.
- **SVD-based denoising** — after aggregation, the combined update is decomposed via SVD and truncated to the top-`r` singular values to filter client-specific noise while keeping the adapter compact.
- **Sustainability tracking** — CodeCarbon measures per-client and server energy consumption every round, converted to CO₂ emissions using a fixed global carbon intensity factor.

The framework is evaluated on three NLP classification tasks (IMDB sentiment, AG News topic classification, Emotion recognition) across four transformer backbones (DistilBERT, TinyBERT, MiniLM, ALBERT), under both IID and Non-IID client data distributions.

---

## 2. High-Level Architecture

```text
                    ┌─────────────────────┐
                    │  Streamlit Dashboard│
                    └──────────┬──────────┘
                               │
                               ▼
┌───────────────────────────────────────────────────────────┐
│                    AES-FedLoRA Server                      │
│                                                             │
│  Global LoRA Adapters      Update Buffer (K)                │
│  First-K Collection        Coordinate-wise Median            │
│  SVD Denoising Engine      Checkpoint Manager                │
│  Metrics / Carbon Tracker  Aggregation Scheduling             │
└───────────────────────┬─────────────────────────────────────┘
                         │
          ┌──────────────┼──────────────┐
          │              │              │
          ▼              ▼              ▼
      Client 1        Client 2   ...  Client N (N = 10)
   Local LoRA Fine-Tuning + Adaptive Early Stopping
```

---

## 3. Directory Structure

```text
aes_fedlora/
│
├── main.py
│
├── configs/
│   ├── config.yaml
│   ├── model.yaml
│   └── training.yaml
│
├── server/
│   ├── aggregation.py        # coordinate-wise median aggregation + staleness exclusion
│   ├── svd.py                 # SVD denoising / rank-r reconstruction
│   ├── checkpoint.py
│   ├── metrics.py
│   └── server.py
│
├── clients/
│   ├── client.py
│   ├── trainer.py
│   ├── early_stopping.py      # adaptive early stopping (epsilon, patience)
│   └── updater.py
│
├── models/
│   ├── lora_model.py
│   ├── distilbert.py
│   ├── tinybert.py
│   ├── minilm.py
│   └── albert.py
│
├── data/
│   ├── loader.py
│   ├── tokenizer.py
│   ├── partition.py           # Dirichlet IID / Non-IID partitioning
│   └── preprocessing.py
│
├── sustainability/
│   └── carbon_tracker.py      # CodeCarbon integration
│
├── evaluation/
│   ├── test.py
│   ├── benchmark.py
│   └── inference.py
│
├── dashboard/
│   └── app.py
│
├── checkpoints/
├── logs/
├── results/
└── reports/
```

---

## 4. Mathematical Formulation

### 4.1 Global Federated Objective

For `N` clients, each with local dataset `D_i`:

```
F_i(W) = (1 / |D_i|) · Σ_{(x,y)∈D_i} ℓ(f(x; W), y)

F(W)   = Σ_{i=1}^{N} ( |D_i| / Σ_j |D_j| ) · F_i(W)

W*     = argmin_W F(W)
```

### 4.2 LoRA Adaptation

The pretrained weight matrix `W_0` is frozen; only a low-rank update is trained:

```
ΔW = B·A
W  = W_0 + B·A

B ∈ R^{d×r},   A ∈ R^{r×m},   r ≪ d, m
```

Trainable parameters drop from `d·m` to `r·(d + m)`.
Communication cost per client per round: `C = r·(d + m)` — substantially smaller than transmitting full model parameters (`d·m`).

### 4.3 Adaptive Early Stopping

Let `L_i^(e)` be client `i`'s validation loss after local epoch `e`:

```
ΔL_i^(e) = L_i^(e-1) - L_i^(e)
```

Local training stops when `|ΔL_i^(e)| < ε` holds for `p` consecutive epochs. A held-out validation split (20% of each client's local data) is used to evaluate the criterion after every epoch, reducing sensitivity to noisy single-epoch fluctuations.

### 4.4 Staleness Exclusion

Rather than weighting updates by freshness, AES-FedLoRA simply **excludes** clients that are too slow:

```
T_max = 2 × (average training time across clients)
```

A client is only eligible for inclusion in the current round's aggregation buffer if its predicted/actual training time is within `T_max`.

### 4.5 Asynchronous First-K Median Aggregation

The server does **not** wait for all `N` clients. Once the first `K` eligible updates arrive:

```
ΔA_g = median_{i=1}^{K} (ΔA_i)
ΔB_g = median_{i=1}^{K} (ΔB_i)
```

The coordinate-wise median (not a weighted mean) is what provides robustness against outlier or unrepresentative client updates — this is empirically validated in the paper (see the median-vs-mean robustness figures).

### 4.6 SVD-Based Denoising

After aggregation, the combined update is reconstructed and decomposed:

```
ΔW_agg = ΔB_g · ΔA_g
ΔW_agg = U · Σ · Vᵀ            (full SVD)
```

Only the top-`r` singular values/vectors are retained:

```
ΔW_denoised = U_r · Σ_r · V_rᵀ
```

The denoised global adapters are reconstructed as:

```
B_g = U_r · √Σ_r
A_g = √Σ_r · V_rᵀ
```

---

## 5. Training Pipeline

```text
Load Dataset
     ↓
Tokenize
     ↓
Dirichlet Partition (IID: α=1.5, Non-IID: α=0.5)
     ↓
Create N=10 Clients
     ↓
Inject LoRA Adapters (rank r=8)
     ↓
Initialize Server
     ↓
┌─────────────── Federated Round ───────────────┐
│  Broadcast global adapters → clients            │
│  Local LoRA training + adaptive early stopping  │
│  Staleness exclusion (T_max check)              │
│  Collect first K client updates                 │
│  Coordinate-wise median aggregation             │
│  SVD-based denoising                            │
│  Update global adapters                         │
│  Track energy / carbon (CodeCarbon)             │
└──────────────────────────────────────────────┘
     ↓ (repeat for T=50 rounds)
Save Checkpoint
     ↓
Evaluate
     ↓
Dashboard Update
```

---

## 6. Checkpointing

A checkpoint is saved every communication round:

```text
checkpoints/checkpoint_round_1.pt
checkpoints/checkpoint_round_2.pt
...
checkpoints/checkpoint_round_50.pt
checkpoints/best_model.pt
```

Each checkpoint stores: global LoRA adapters, current communication round, validation metrics, energy/carbon statistics, communication volume, and the experiment configuration.

---

## 7. Testing / Inference Pipeline

```text
Load best_model.pt
     ↓
Merge LoRA adapters into base model
     ↓
Run Evaluation
     ↓
Generate Metrics (Accuracy, Precision, Recall, F1)
     ↓
Generate Graphs (accuracy/loss progression, energy, carbon, comm. cost)
     ↓
Generate Report
```

---

## 8. Dashboard Graphs

1. Loss vs Round (IID / Non-IID)
2. Accuracy vs Round (IID / Non-IID)
3. F1 vs Round
4. Validation Loss Convergence
5. Communication Cost vs Round
6. Energy Consumption vs Round
7. Carbon Emissions vs Round
8. Median vs. Mean Aggregation Stability
9. Client Participation per Round
10. Early Stopping Frequency
11. Training Time Distribution Across Methods
12. Client Epoch Distribution (with/without early stopping)

---

## 9. Datasets and Models

**Datasets**

| Dataset | Samples | Classes | Task |
|---|---|---|---|
| IMDB | 50,000 | 2 | Sentiment Classification |
| AG News | 120,000 | 4 | Topic Classification |
| Emotion | ~20,000 | 6 | Emotion Classification |

**Models**

| Model | Parameters |
|---|---|
| DistilBERT | 66M |
| TinyBERT | 14M |
| MiniLM | 22M |
| ALBERT | 12M |

**Federated Setup**

```
Clients (N)          = 10
Aggregation Buffer (K) = 5
Communication Rounds (T) = 50
LoRA Rank (r)         = 8
LoRA Scaling (α)      = 16
Dropout               = 0.1
Batch Size            = 16
Learning Rate         = 1e-4 (AdamW)
Early Stopping ε      = 0.01
Patience (p)          = 2
Max Local Epochs      = 10
Max Staleness (T_max) = 2 × average client training time
Carbon Intensity (γ)  = 0.45 kgCO2/kWh
```

---

## 10. Example Run

```bash
python -m aes_fedlora.main \
  --mode simulation \
  --profile cpu_research.yaml \
  --model-name distilbert-base-uncased \
  --model-type distilbert \
  --dataset-name imdb \
  --num-labels 2 \
  --max-sequence-length 256 \
  --num-clients 10 \
  --buffer-size 5 \
  --global-rounds 50 \
  --client-fraction 1.0 \
  --partition-alpha 0.5 \
  --aggregation-reduction coordinate_median \
  --enable-staleness-exclusion true \
  --staleness-max-multiplier 2.0 \
  --lora-rank 8 \
  --lora-alpha 16 \
  --lora-dropout 0.1 \
  --local-epochs 10 \
  --batch-size 16 \
  --learning-rate 0.0001 \
  --early-stopping-epsilon 0.01 \
  --early-stopping-patience 2 \
  --svd-rank 8 \
  --carbon-intensity 0.45 \
  --enable-codecarbon true \
  --codecarbon-project-name AES-FedLoRA
```

Use `--mode train` for real sequential fine-tuning rather than simulation.

**Comparison / ablation run** (weighted-mean baseline instead of the paper's default median aggregation):

```bash
python -m aes_fedlora.main \
  ... \
  --aggregation-reduction weighted_mean
```

**Dashboard**

```bash
streamlit run aes_fedlora/dashboard/streamlit_app.py
```

or the dependency-light version:

```bash
python -m aes_fedlora.dashboard.app --host 127.0.0.1 --port 8501
```

Each run writes figures to `results/plots`, `results/aggregation`, `results/reconstruction`, and a combined indexed copy under `results/all_figures`.

> **Note:** The paper's reported results use **coordinate-wise median aggregation** with **staleness-based exclusion** as the default configuration (`--aggregation-reduction coordinate_median`). A staleness-*weighted mean* variant is available as an ablation/comparison option but is not the method evaluated in the main results tables.

---

## 11. Final Deliverables

1. Federated Training Engine
2. LoRA Fine-Tuning System
3. Asynchronous First-K Median Aggregation Engine
4. Adaptive Early Stopping Module
5. Staleness Exclusion Module
6. SVD Reconstruction / Denoising Module
7. Checkpoint Manager
8. Evaluation Suite
9. Streamlit Dashboard
10. Sustainability (Energy / Carbon) Tracker
11. Thesis / Paper Experimental Results Generator

---

## 12. Repository

**GitHub:** [Riyans13h/AES-FED-LORA-Single](https://github.com/Riyans13h/AES-FED-LORA-Single)

```bash
git clone https://github.com/Riyans13h/AES-FED-LORA-Single.git
cd AES-FED-LORA-Single
pip install -r requirements.txt
```

Configuration files and dataset partitioning scripts for reproducing the paper's results are included in `configs/`.

## 13. Citation

If you use this framework, please cite the accompanying paper:

```
AES-FedLoRA: Adaptive Early Stopping Federated Low-Rank Adaptation
for Sustainable Large Language Models. (2026).
```
