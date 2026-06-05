# AES-FedLoRA CPU Execution Guide

AES-FedLoRA is configured for CPU-first research runs on a single machine with
16-32 GB RAM and 10 sequential simulated clients.

## Recommended Commands

Run the fast local pipeline simulation:

```bash
python -m aes_fedlora.main --profile cpu_research.yaml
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
- `aes_fedlora/results/cpu_feasibility_report.md`
- `aes_fedlora/results/final_report/final_report.md`

## Troubleshooting

- If memory is high, reduce `dataset_fraction`.
- If training is slow, keep `batch_size: 8` and increase
  `gradient_accumulation_steps` rather than increasing batch size.
- If the machine becomes unresponsive, keep `dataloader_num_workers: 0`.
- TinyLlama is optional and should not be used as the default CPU model.
