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
  --aggregation-mode MODE_C \
  --aggregation-reduction coordinate_median \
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

CodeCarbon tracking is implemented in
`aes_fedlora/utils/codecarbon_tracker.py`; training uses it for client and
server scopes and saves per-scope measurements under
`aes_fedlora/results/codecarbon/`.

## Carbon measurement and research reporting

Treat CodeCarbon results as **operational-emission estimates**, not as direct
meter readings for every hardware component and not as a complete lifecycle
assessment. CodeCarbon may estimate hardware power when direct measurements
are unavailable; report this limitation alongside results.

The training pipeline also writes estimated per-round emissions using
`--carbon-intensity` (default: `0.45` kgCO2/kWh). This is a fallback
assumption, not a cited regional grid factor. For research comparisons, provide
a credible source, geographic region, and reference year for any configured
grid-intensity value. When using CodeCarbon's regional estimate, report that
source and the detected/selected region as well.

For reproducibility, report the CodeCarbon version, hardware configuration,
operating system, region/grid-factor source and year, and whether values came
from CodeCarbon or the CPU-power fallback. Keep hardware and software
configurations identical across compared models, repeat experiments, and
report variability. The per-client/server CSVs are instrumented scopes; their
sum should not be presented as a whole-workflow measurement because loading,
evaluation, and report-generation work may fall outside those scopes.

References:

1. CodeCarbon, *Measurement Methodology* and *Accuracy and Limitations*:
   [official documentation](https://docs.codecarbon.io/).
2. CodeCarbon source repository: <https://github.com/mlco2/codecarbon>.
3. CodeCarbon software citation: DOI
   [10.5281/zenodo.4658424](https://doi.org/10.5281/zenodo.4658424).
   Cite the DOI/version appropriate to the CodeCarbon release actually used;
   do not assume this DOI describes every release.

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
- `aes_fedlora/results/codecarbon/client_measurements.csv`
- `aes_fedlora/results/codecarbon/server_measurements.csv`
- `aes_fedlora/results/codecarbon/clients/round_*_client_*_emissions.csv`
- `aes_fedlora/results/codecarbon/server/round_*_server_emissions.csv`
- `aes_fedlora/results/codecarbon_measurements.csv`
- `aes_fedlora/results/cpu_feasibility_report.md`
- `aes_fedlora/results/final_report/final_report.md`

## Troubleshooting

- If memory is high, reduce `dataset_fraction`.
- If training is slow, keep `batch_size: 8` and increase
  `gradient_accumulation_steps` rather than increasing batch size.
- If the machine becomes unresponsive, keep `dataloader_num_workers: 0`.
- TinyLlama is optional and should not be used as the default CPU model.
