# AES-FedLoRA CPU Execution Guide

AES-FedLoRA is configured for CPU-first research runs on a single machine with
16-32 GB RAM and 10 sequential simulated clients.

## Recommended Commands

Run the fast local pipeline simulation:

The journal-paper reduction is enabled by default with
`--aggregation-reduction coordinate_median`. Use `weighted_mean` only for a
baseline or ablation run.

```bash
python -m aes_fedlora.main --profile cpu_research.yaml
```

Run the journal-paper style simulation with all main experiment inputs supplied
from the command line:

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

For real sequential CPU fine-tuning, change `--mode simulation` to `--mode train`.

Run the Streamlit UI after or during a training run:

```bash
streamlit run aes_fedlora/dashboard/streamlit_app.py
```

Run the dependency-light HTML UI:

```bash
python -m aes_fedlora.dashboard.app --host 127.0.0.1 --port 8501
```

Run a quick smoke/debug profile:

```bash
python -m aes_fedlora.main --profile debug.yaml
```

Load AG News through the dataset loader:

```python
from aes_fedlora.data.loader import DatasetLoader

dataset = DatasetLoader(dataset_fraction=0.1).load_dataset_by_name("ag_news")
```

## CPU Defaults

- Model: `distilbert-base-uncased`
- LoRA target modules: `q_lin`, `v_lin`
- Federated clients: 10
- Client execution: sequential
- Multiprocessing/distributed training: disabled
- DataLoader workers: 0 by default
- Mixed precision: disabled on CPU
- Batch size: 8
- Gradient accumulation: 2
- CPU power estimate: 65 W

## Expected Runtime

Approximate CPU runtimes depend heavily on dataset fraction:

| Profile | Dataset Fraction | Expected Use |
| --- | ---: | --- |
| `debug.yaml` | 0.05 | Smoke tests and wiring checks |
| `cpu_research.yaml` | 1.0 | Main CPU research profile |

For 16 GB RAM, start with `dataset_fraction: 0.05` or `0.1`. For 32 GB RAM,
`0.25` to `1.0` is more realistic depending on background system load.

## Hardware Recommendations

- 8+ CPU cores recommended
- 16 GB RAM minimum for small fractions
- 32 GB RAM recommended for full IMDB/AG News/Emotion runs
- SSD storage recommended for Hugging Face dataset cache

## Outputs

The runnable project writes:

- `aes_fedlora/checkpoints/`
- `aes_fedlora/logs/`
- `aes_fedlora/results/`
- `aes_fedlora/results/all_figures/`
- `aes_fedlora/results/codecarbon/`
- `aes_fedlora/results/codecarbon_measurements.csv`
- `aes_fedlora/results/cpu_feasibility_report.md`
- `aes_fedlora/results/final_report/final_report.md`

## Troubleshooting

- If memory is high, reduce `dataset_fraction`.
- If training is slow, keep `batch_size: 8` and increase
  `gradient_accumulation_steps` rather than increasing batch size.
- If the machine becomes unresponsive, keep `dataloader_num_workers: 0`.
- TinyLlama is optional and should not be used as the default CPU model.
