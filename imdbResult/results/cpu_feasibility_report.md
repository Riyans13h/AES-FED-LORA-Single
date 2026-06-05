# CPU Feasibility Report

## Configuration

- Model: `distilbert-base-uncased`
- Dataset: `imdb`
- Dataset fraction: `0.5`
- Clients: `7`
- Buffer size: `5`
- Global rounds: `15`
- Local epochs: `3`
- Batch size: `8`
- Gradient accumulation: `2`
- LoRA rank: `8`

## Estimated Runtime

- Sequential client steps: `315`
- Recommended execution: sequential CPU clients, no multiprocessing
- Mixed precision: disabled

## Memory Requirements

- Recommended RAM: 16-32 GB
- DataLoader workers: `0`
- Dynamic batch sizing: `True`

## Communication Cost

- LoRA parameters per adapter pair: `12288`
- Estimated total communication bytes in simulation: `491520.00`
- Communication reduction ratio `(2dr)/(d^2)`: `0.020833`

## Energy and Carbon Estimate

- CPU power estimate: `65.0` W
- Estimated energy: `0.0478445069` kWh
- Estimated carbon: `0.0215300281` kgCO2

## Storage Estimate

- Estimated checkpoint storage for LoRA deltas: `0.7031` MB
