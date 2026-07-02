# AES-FedLoRA

# Complete System Design Specification (Implementation Version)

## 1. Project Goal

Develop a complete federated fine-tuning framework for Large Language Models that:

* Supports LoRA fine-tuning
* Simulates 10 federated clients
* Uses asynchronous aggregation
* Uses adaptive early stopping
* Uses staleness-aware weighting
* Uses SVD low-rank reconstruction
* Saves global checkpoints
* Supports later testing/inference
* Tracks sustainability metrics
* Provides real-time visualization dashboard

The entire system runs on a single machine using Python.

---

# 2. High-Level Architecture

```text
                    ┌────────────────────┐
                    │ Streamlit Dashboard│
                    └──────────┬─────────┘
                               │
                               ▼

┌─────────────────────────────────────────────────────┐
│                AES-FedLoRA Server                   │
│                                                     │
│  Global Model                                       │
│  LoRA Adapters                                      │
│  Aggregation Engine                                │
│  SVD Engine                                         │
│  Checkpoint Manager                                │
│  Metrics Collector                                 │
└───────────────┬────────────────────────────────────┘
                │
      ┌─────────┼─────────┐
      │         │         │

      ▼         ▼         ▼

 Client1    Client2    Client3

      .
      .
      .

 Client10
```

---

# 3. Directory Structure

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
│   ├── aggregation.py
│   ├── svd.py
│   ├── checkpoint.py
│   ├── metrics.py
│   └── server.py
│
├── clients/
│   ├── client.py
│   ├── trainer.py
│   ├── early_stopping.py
│   └── updater.py
│
├── models/
│   ├── lora_model.py
│   ├── distilbert.py
│   └── tinyllama.py
│
├── data/
│   ├── loader.py
│   ├── tokenizer.py
│   ├── partition.py
│   └── preprocessing.py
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
│
├── logs/
│
├── results/
│
└── reports/
```

---

# 4. Mathematical Formulation

## Global Objective

For N clients:

[
F(W)=\sum_{i=1}^{N}\frac{|D_i|}{\sum_j |D_j|}F_i(W)
]

where

[
F_i(W)=
\frac{1}{|D_i|}
\sum_{(x,y)\in D_i}
\ell(f(x;W),y)
]

---

# 5. LoRA Formulation

Frozen model:

[
W_0
]

Adapter update:

[
\Delta W = BA
]

Final weight:

[
W = W_0 + BA
]

where

[
A\in \mathbb{R}^{r\times d}
]

[
B\in \mathbb{R}^{d\times r}
]

Communication complexity:

[
O(2dr)
]

instead of

[
O(d^2)
]

---

# 6. Early Stopping

Validation loss:

[
L_t
]

Improvement:

[
\Delta L_t
==========

## L_{t-1}

L_t
]

Stopping condition:

[
\Delta L_t < \epsilon
]

for

[
p
]

consecutive epochs.

Recommended:

[
\epsilon = 0.01
]

[
p = 2
]

---

# 7. Staleness

Client version:

[
v_i
]

Server version:

[
v
]

Staleness:

[
s_i
===

v-v_i
]

---

# 8. Weight Function

[
\alpha_i
========

\frac{e_i}{1+s_i}
]

where

[
e_i
]

is local training epochs.

---

# 9. Aggregation

[
\Delta A_g
==========

\frac
{
\sum_{i=1}^{K}
\alpha_i\Delta A_i
}
{
\sum_{i=1}^{K}
\alpha_i
}
]

[
\Delta B_g
==========

\frac
{
\sum_{i=1}^{K}
\alpha_i\Delta B_i
}
{
\sum_{i=1}^{K}
\alpha_i
}
]

---

# 10. SVD Reconstruction

Combined update:

[
\Delta W_g
==========

\Delta B_g
\Delta A_g
]

Decompose:

[
\Delta W_g
==========

U\Sigma V^T
]

Retain rank r:

[
U_r
]

[
\Sigma_r
]

[
V_r
]

Reconstruct:

[
B_g
===

U_r\sqrt{\Sigma_r}
]

[
A_g
===

\sqrt{\Sigma_r}V_r^T
]

---

# 11. Training Pipeline

```text
Load Dataset

↓

Tokenize

↓

Dirichlet Partition

↓

Create 10 Clients

↓

Inject LoRA

↓

Initialize Server

↓

Federated Training

↓

Aggregation

↓

SVD

↓

Save Checkpoint

↓

Evaluate

↓

Dashboard Update
```

---

# 12. Checkpointing

Save every round:

```text
checkpoint_round_1.pt
checkpoint_round_2.pt
...
checkpoint_round_50.pt
```

Store:

* LoRA adapters
* Global version
* Metrics
* Optimizer state

Best model:

```text
best_model.pt
```

---

# 13. Testing Pipeline

After training:

```text
Load best_model.pt

↓

Merge LoRA

↓

Run Evaluation

↓

Generate Metrics

↓

Generate Graphs

↓

Generate Report
```

Metrics:

* Accuracy
* Precision
* Recall
* F1
* Loss
* Communication Cost
* Energy Estimate

---

# 14. Dashboard Graphs

Required graphs:

1. Loss vs Round

2. Accuracy vs Round

3. F1 vs Round

4. Validation Loss vs Round

5. Communication Cost vs Round

6. Energy Consumption vs Round

7. Carbon Emission vs Round

8. Average Staleness vs Round

9. Client Participation

10. Early Stopping Frequency

11. Training Time per Round

12. Client Epoch Distribution

---

# 
Datasets:

* IMDB
* AG News
* Emotion
* Alpaca

Models:

* DistilBERT
* TinyLlama

Clients:

[
N=10
]

Buffer:

[
K=5
]

Rounds:

[
T=50
]

LoRA Rank:

[
r=8
]

---

# 16. Final Deliverables

1. Federated Training Engine

2. LoRA Fine-Tuning System

3. Asynchronous Aggregation Engine

4. Early Stopping Module

5. SVD Reconstruction Module

6. Checkpoint Manager

7. Evaluation Suite

8. Streamlit Dashboard

9. Graph Generator

10. Thesis Experimental Results Generator

This specification should be sufficient for an implementation agent to build the complete AES-FedLoRA system from scratch.

---

# 17. Command-Line Journal Paper Run

The implementation can be started with journal-paper settings supplied from the
command line instead of editing source code:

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
  --global-rounds 20 \
  --client-fraction 1.0 \
  --partition-alpha 0.5 \
  --allow-stale-updates true \
  --staleness-weighting true \
  --aggregation-mode MODE_C \
  --lora-rank 8 \
  --lora-alpha 16 \
  --lora-dropout 0.05 \
  --target-modules q_lin,v_lin \
  --local-epochs 3 \
  --batch-size 8 \
  --learning-rate 0.0001 \
  --early-stopping-epsilon 0.01 \
  --early-stopping-patience 2 \
  --gradient-accumulation-steps 2 \
  --dataset-fraction 1.0 \
  --reconstruction-mode MODE_B \
  --svd-energy-threshold 0.95 \
  --carbon-intensity 0.45 \
  --enable-codecarbon true \
  --codecarbon-project-name AES-FedLoRA
```

Use `--mode train` for real sequential CPU fine-tuning.

Run the Streamlit dashboard:

```bash
streamlit run aes_fedlora/dashboard/streamlit_app.py
```

Run the dependency-light HTML dashboard:

```bash
python -m aes_fedlora.dashboard.app --host 127.0.0.1 --port 8501
```

Each run writes paper/result figures under `aes_fedlora/results/plots`,
`aes_fedlora/results/aggregation`, `aes_fedlora/results/reconstruction`, and a
combined indexed copy under `aes_fedlora/results/all_figures`.

The paper's `coordinate_median` aggregation reduction is enabled by default.
Use `--aggregation-reduction weighted_mean` for comparison experiments.
