# AES-FED-LORA-Single

Start the journal-paper style AES-FedLoRA simulation with command-line inputs:

Coordinate-wise median is the default paper reduction; select the weighted
baseline explicitly with `--aggregation-reduction weighted_mean`.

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

Use `--mode train` instead of `--mode simulation` for real sequential CPU fine-tuning.

Run the UI:

```bash
streamlit run aes_fedlora/dashboard/streamlit_app.py
```

Dependency-light UI:

```bash
python -m aes_fedlora.dashboard.app --host 127.0.0.1 --port 8501
```
