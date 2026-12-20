# AES-FedLoRA

**Adaptive Early Stopping Federated Low‑Rank Adaptation for Sustainable Large Language Models**

[![Repo](https://img.shields.io/badge/GitHub-AES--FED--LORA--Single-blue?logo=github)](https://github.com/Riyans13h/AES-FED-LORA-Single)  
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)  
[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)  
[![CodeCarbon](https://img.shields.io/badge/CodeCarbon-integrated-brightgreen)](https://codecarbon.io/)  
[![Transformers](https://img.shields.io/badge/Transformers-4.20+-orange)](https://github.com/huggingface/transformers)  
[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/....) <!-- replace with actual link -->

**AES‑FedLoRA** is a federated fine‑tuning framework for large language models that combines **LoRA** (Low‑Rank Adaptation) with **adaptive early stopping**, **asynchronous first‑K median aggregation**, and **SVD‑based denoising** – while actively tracking energy consumption and carbon emissions via CodeCarbon.

This repository provides the complete implementation for the system described in our paper:

> *AES‑FedLoRA: Adaptive Early Stopping Federated Low‑Rank Adaptation for Sustainable Large Language Models* (2026).

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
  - [System Overview](#system-overview)
  - [Federated Training Sequence](#federated-training-sequence)
  - [Adaptive Early Stopping Logic](#adaptive-early-stopping-logic)
  - [Aggregation & Denoising Pipeline](#aggregation--denoising-pipeline)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Datasets and Models](#datasets-and-models)
- [Training](#training)
- [Evaluation](#evaluation)
- [Dashboard](#dashboard)
- [Results](#results)
- [Citation](#citation)
- [License](#license)
- [Contributing](#contributing)

---

## Overview

Federated fine‑tuning of LLMs is resource‑intensive. Conventional approaches waste computation by forcing every client to run a fixed number of local epochs, and waste server time by waiting synchronously for all clients to respond. **AES‑FedLoRA** addresses both issues with four core innovations:

1. **LoRA adaptation** – Only low‑rank adapter matrices are trained and transmitted; the backbone stays frozen, reducing communication by >99%.
2. **Adaptive early stopping** – Each client stops local training as soon as its validation loss stops improving, saving up to 40% of client computation.
3. **Asynchronous first‑K median aggregation** – The server aggregates the first `K` eligible client updates using a **coordinate‑wise median**, which is robust to outliers and reduces waiting time.
4. **SVD‑based denoising** – After aggregation, the combined update is decomposed and reconstructed with only the top‑`r` singular components, filtering client‑specific noise.

The project includes a sustainability tracking layer that records CodeCarbon
operational-emission estimates for instrumented client and server scopes.
These estimates are not direct meter readings for every hardware component and
do not represent a complete lifecycle assessment.

The framework is evaluated on three NLP classification tasks (IMDB sentiment, AG News topic classification, Emotion recognition) across four transformer backbones (DistilBERT, TinyBERT, MiniLM, ALBERT), under both IID and Non‑IID client data distributions.

---

## Key Features

- ✅ **Parameter‑Efficient Fine‑Tuning** – LoRA reduces trainable parameters by >99% compared to full fine‑tuning.
- ✅ **Adaptive Early Stopping** – Each client stops after `p` consecutive epochs with validation loss improvement below `ε`.
- ✅ **Asynchronous First‑K Aggregation** – Server aggregates as soon as `K` out of `N` clients respond, reducing round time.
- ✅ **Coordinate‑Wise Median** – Outlier‑robust aggregation (default), with weighted‑mean ablation available.
- ✅ **Staleness Exclusion** – Clients whose training time exceeds `2×` the average are excluded from the current round.
- ✅ **SVD Denoising** – Post‑aggregation SVD truncation reduces noise and keeps adapters compact.
- ✅ **Energy & Carbon Tracking** – Integrated CodeCarbon records operational energy and emissions estimates; the CPU-power fallback is labeled separately.
- ✅ **Streamlit Dashboard** – Visualise accuracy, loss, energy, carbon, and aggregation statistics in real time.
- ✅ **Modular Design** – Easily swap datasets, backbones, and aggregation strategies.
- ✅ **Comprehensive Checkpointing** – Save model state, metrics, and energy data every round.

---

## Architecture

The system consists of a central server coordinating `N` clients. The following diagrams illustrate the key workflows.

> **Note:** Diagrams use [Mermaid](https://mermaid.js.org/) syntax. They render automatically on GitHub, GitLab, and many Markdown editors. If you're viewing this file locally, you may need a Mermaid plugin.

### System Overview

```mermaid
flowchart TD
    subgraph Dashboard[Streamlit Dashboard]
        D1[Real-time Metrics]
        D2[Energy & Carbon Plots]
        D3[Participation Stats]
    end

    subgraph Server[AES-FedLoRA Server]
        S1[Global LoRA Adapters]
        S2[Update Buffer - First K]
        S3[Coordinate-wise Median Aggregator]
        S4[SVD Denoising Engine]
        S5[Staleness Excluder]
        S6[Checkpoint Manager]
        S7[Carbon Tracker]
    end

    subgraph Clients[Federated Clients]
        C1[Client 1<br>Local Data + LoRA]
        C2[Client 2<br>Local Data + LoRA]
        C3[Client N<br>Local Data + LoRA]
    end

    Dashboard <--> Server
    Server -->|Broadcast Adapters| Clients
    Clients -->|Send Updates| Server
    S1 --> S5
    S5 --> S2
    S2 --> S3
    S3 --> S4
    S4 -->|Update Global Adapters| S1
    S7 -->|Logs Energy| Dashboard
```

### Federated Training Sequence

The sequence diagram shows the interaction between server and clients over multiple communication rounds, highlighting the asynchronous aggregation and early stopping logic.

```mermaid
sequenceDiagram
    participant S as Server
    participant C1 as Client 1
    participant C2 as Client 2
    participant CN as Client N

    loop For each round t = 1 to T
        S->>C1: Broadcast Global LoRA (A, B)
        S->>C2: Broadcast Global LoRA (A, B)
        S->>CN: Broadcast Global LoRA (A, B)

        par Local Training (Parallel)
            C1->>C1: Train locally (Max 10 epochs)
            C1->>C1: Validate after each epoch
            alt Loss improvement < ε for p epochs
                C1->>C1: Early Stop
            end
            C1->>S: Return updated (ΔA, ΔB)
        and
            C2->>C2: Train locally...
            C2->>C2: Validate...
            C2->>S: Return updated (ΔA, ΔB)
        and
            CN->>CN: Train locally...
            CN->>CN: Validate...
            CN->>S: Return updated (ΔA, ΔB)
        end

        Note over S: Wait for first K eligible updates
        Note over S: Exclude stale clients (> T_max)

        S->>S: Coordinate-wise Median of (ΔA, ΔB)
        S->>S: SVD Denoising (Truncate to rank r)
        S->>S: Update Global Adapters
        S->>S: Log Energy & Carbon (CodeCarbon)
        S->>S: Save Checkpoint
    end
```

### Adaptive Early Stopping Logic (Client-Side)

The decision flow inside each client determines when to stop local training early to save energy.

```mermaid
flowchart TD
    A[Start Local Round] --> B[Receive Global Adapters]
    B --> C[Set Epoch e = 1]
    C --> D[Train for one Epoch]
    D --> E[Evaluate Validation Loss Loss_e]
    E --> F{Is e > 1?}
    F -- No --> G[Increment e]
    G --> D
    F -- Yes --> H[Compute dLoss = Loss_{e-1} - Loss_e]
    H --> I{dLoss < Epsilon?}
    I -- No --> J[Reset Patience Counter]
    J --> K{Reached Max Epochs?}
    K -- No --> G
    K -- Yes --> L[Stop Training]
    I -- Yes --> M[Increment Patience Counter]
    M --> N{Patience >= p?}
    N -- Yes --> L
    N -- No --> K
    L --> O[Send Updated Adapters to Server]
```

### Aggregation & Denoising Pipeline

The server-side processing of client updates—filtering, aggregating, and denoising—is illustrated below.

```mermaid
flowchart LR
    subgraph Input[Client Updates]
        U1[Update 1]
        U2[Update 2]
        UK[Update K]
    end

    subgraph Filtering[Staleness Filter]
        F1{Training Time < T_max?}
        F2{Training Time < T_max?}
        FK{Training Time < T_max?}
    end

    subgraph Aggregation[Median Aggregation]
        M1[Coordinate-wise Median of Delta A]
        M2[Coordinate-wise Median of Delta B]
    end

    subgraph Denoising[SVD Denoising]
        D1[Reconstruct dW = dB · dA]
        D2[Full SVD: U Sigma V^T]
        D3[Truncate to Top-r: U_r Sigma_r V_r^T]
        D4[Reconstruct Adapters: B_g, A_g]
    end

    U1 --> F1
    U2 --> F2
    UK --> FK
    F1 -->|Eligible| M1
    F2 -->|Eligible| M1
    FK -->|Eligible| M1
    F1 -->|Eligible| M2
    F2 -->|Eligible| M2
    FK -->|Eligible| M2
    M1 --> D1
    M2 --> D1
    D1 --> D2
    D2 --> D3
    D3 --> D4
    D4 --> G[Update Global Adapters]
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/Riyans13h/AES-FED-LORA-Single.git
cd AES-FED-LORA-Single

# Create a virtual environment (optional)
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Requirements** (see `requirements.txt` for full list):
- Python ≥ 3.8
- PyTorch ≥ 1.12.0
- Transformers ≥ 4.20.0
- Datasets ≥ 2.4.0
- CodeCarbon ≥ 2.2.0
- Streamlit ≥ 1.12.0
- NumPy, SciPy, scikit‑learn, pandas, matplotlib, seaborn

---

## Quick Start

Run a full federated simulation with the default settings:

```bash
python -m aes_fedlora.main \
  --mode simulation \
  --model-name distilbert-base-uncased \
  --model-type distilbert \
  --dataset-name imdb \
  --num-labels 2 \
  --num-clients 10 \
  --buffer-size 5 \
  --global-rounds 50 \
  --partition-alpha 0.5 \
  --aggregation-reduction coordinate_median \
  --enable-staleness-exclusion true \
  --lora-rank 8 \
  --early-stopping-epsilon 0.01 \
  --early-stopping-patience 2 \
  --enable-codecarbon true
```

This will:
- Partition the IMDB dataset into 10 clients (Non‑IID, α=0.5).
- Fine‑tune DistilBERT with LoRA rank 8.
- Use first‑K median aggregation (K=5) and staleness exclusion.
- Track energy/carbon with CodeCarbon.
- Save checkpoints and results in `checkpoints/` and `results/`.

After training, launch the dashboard:

```bash
streamlit run aes_fedlora/dashboard/streamlit_app.py
```

---

## Configuration

All parameters can be set via command‑line arguments or YAML config files under `configs/`. Key options include:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model-name` | Pretrained model identifier | `distilbert-base-uncased` |
| `--dataset-name` | `imdb`, `ag_news`, or `emotion` | `imdb` |
| `--num-clients` | Total number of clients | `10` |
| `--buffer-size` | Number of clients to wait for (`K`) | `5` |
| `--global-rounds` | Communication rounds (`T`) | `50` |
| `--partition-alpha` | Dirichlet concentration (1.5 = IID, 0.5 = Non‑IID) | `0.5` |
| `--aggregation-reduction` | `coordinate_median` or `weighted_mean` | `coordinate_median` |
| `--enable-staleness-exclusion` | Enable/disable staleness filtering | `true` |
| `--staleness-max-multiplier` | `T_max` factor relative to average time | `2.0` |
| `--lora-rank` | LoRA rank (`r`) | `8` |
| `--local-epochs` | Max local epochs per round | `10` |
| `--early-stopping-epsilon` | Improvement threshold (`ε`) | `0.01` |
| `--early-stopping-patience` | Consecutive epochs without improvement (`p`) | `2` |
| `--svd-rank` | Rank for SVD denoising | `8` |
| `--carbon-intensity` | CO₂ per kWh (kg) | `0.45` |
| `--enable-codecarbon` | Track energy/carbon | `true` |

For advanced configuration, copy and modify the example YAMLs:

```bash
cp configs/config.yaml my_config.yaml
python -m aes_fedlora.main --config my_config.yaml
```

---

## Datasets and Models

### Datasets

| Dataset | Samples | Classes | Task |
|---------|---------|---------|------|
| **IMDB** | 50,000 | 2 | Sentiment classification |
| **AG News** | 120,000 | 4 | Topic classification |
| **Emotion** | ~20,000 | 6 | Emotion recognition |

Data is partitioned using a Dirichlet distribution:
- **IID** – `α=1.5` (balanced)
- **Non‑IID** – `α=0.5` (skewed)

### Models

| Model | Parameters | HuggingFace ID |
|-------|------------|----------------|
| **DistilBERT** | 66M | `distilbert-base-uncased` |
| **TinyBERT** | 14M | `huawei-noah/TinyBERT_4L_312D` |
| **MiniLM** | 22M | `microsoft/MiniLM-L12-H384-uncased` |
| **ALBERT** | 12M | `albert-base-v2` |

All models are used with the pretrained backbone frozen; only LoRA adapters are trainable.

---

## Training

The training loop is orchestrated by `server/server.py` and `clients/client.py`. Key steps:

1. **Server** broadcasts global LoRA `A` and `B` matrices to all clients.
2. **Each client**:
   - Loads its local data partition.
   - Performs up to `local_epochs` epochs with AdamW.
   - Evaluates validation loss after each epoch and triggers early stopping if condition met.
   - Returns its updated `A` and `B` to the server.
3. **Server**:
   - Waits for the first `K` eligible updates (excluding stale clients).
   - Computes coordinate‑wise median of all returned `A` and `B` matrices.
   - Reconstructs `ΔW = ΔB·ΔA` and applies SVD denoising.
   - Updates the global adapters and records metrics.
   - Saves a checkpoint and logs energy/carbon usage.

To run training only (without real‑time dashboard), use `--mode train`.

---

## Evaluation

After training, the best model checkpoint (`checkpoints/best_model.pt`) is evaluated on the test set:

```bash
python -m aes_fedlora.evaluation.test --checkpoint checkpoints/best_model.pt
```

Metrics reported:
- Accuracy, Precision, Recall, F1‑score (macro & weighted)
- Loss (cross‑entropy)
- Communication cost (total bytes transferred)
- Total energy (kWh) and CO₂ emissions (kg)

## Sustainability Measurement and Reporting

CodeCarbon's hardware-energy and emissions outputs are estimates: some
component power values may be estimated rather than directly measured. Results
are operational emissions, not a complete lifecycle assessment. In this
project, the per-round `carbon_emission` metric uses CPU-power estimates and
the `--carbon-intensity` setting (default `0.45` kgCO2/kWh); this default is a
fallback assumption, not a sourced regional grid factor. Cite the source,
geographic region, and reference year for any grid-intensity value used in a
research result. If relying on CodeCarbon's regional estimate, report the
region and identify CodeCarbon as its source.

For reproducible comparisons, report the CodeCarbon version, hardware and
software configuration, emissions-factor region/source/year, repeated-run
variability, and whether results are CodeCarbon estimates or CPU-power
fallbacks. Keep hardware configurations identical across compared models.
Client/server scope totals should not be described as whole-workflow totals:
model/data loading, evaluation, and report generation may be outside the
instrumented windows.

References:

1. CodeCarbon, *Measurement Methodology* and *Accuracy and Limitations*,
   [official documentation](https://docs.codecarbon.io/).
2. CodeCarbon source repository: <https://github.com/mlco2/codecarbon>.
3. CodeCarbon software citation DOI:
   [10.5281/zenodo.4658424](https://doi.org/10.5281/zenodo.4658424).
   Cite the DOI/version appropriate to the release actually used.

Visualisations are saved in `results/plots/`:
- Loss / Accuracy vs round
- Energy / Carbon per round
- Communication cost
- Client participation and early stopping frequency
- Median vs mean aggregation stability

---

## Dashboard

Launch the interactive Streamlit dashboard:

```bash
streamlit run aes_fedlora/dashboard/streamlit_app.py
```

**Graphs include:**
1. Training loss vs round (IID / Non‑IID)
2. Accuracy vs round
3. F1 score vs round
4. Validation loss convergence
5. Communication cost per round
6. Energy consumption per round
7. Carbon emissions per round
8. Median vs mean aggregation comparison
9. Client participation per round
10. Early stopping frequency
11. Training time distribution across methods
12. Client epoch distribution (with/without early stopping)

All plots are interactive and can be exported as PNG/SVG.

---

## Results

The paper reports comprehensive results over 50 rounds for all dataset–model combinations under both IID and Non‑IID settings. Key findings:

- **Median aggregation** outperforms weighted‑mean in non‑IID settings, achieving up to 3–5% higher accuracy and better robustness.
- **Adaptive early stopping** reduces client computation by 25–40% without hurting final accuracy.
- **SVD denoising** consistently improves convergence speed and final performance compared to no denoising.
- **Staleness exclusion** reduces the impact of stragglers, improving round time by 20–30%.
- **Sustainability tracking** reports operational emissions estimates; comparisons require matched hardware, repeated runs, and a documented regional emissions factor.

For full tables and ablation studies, please refer to the [paper](#citation) (link to be added upon publication).

---

## Citation

If you use this code or framework in your research, please cite:

```bibtex
@article{riyansh2026aesfedlora,
  title={AES-FedLoRA: Adaptive Early Stopping Federated Low-Rank Adaptation for Sustainable Large Language Models},
  author={Riyansh, ...},
  journal={arXiv preprint},
  year={2026}
}
```

---

## License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

---

## Contributing

We welcome contributions! Please open an issue or pull request for any improvements, bug fixes, or new features.

---

**Repository:** [Riyans13h/AES-FED-LORA-Single](https://github.com/Riyans13h/AES-FED-LORA-Single)

**For questions or collaboration**, please contact the authors.

---

*Happy sustainable federated learning!* 🌱
