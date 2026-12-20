# AES-FED-LORA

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

## Local Docker runner

The local runner executes the existing single-process simulation/training
entry point inside a CPU container. It reads YAML configuration and optional
environment overrides.

```bash
cp .env.example .env
docker compose run --rm aes-fedlora-local
```

## Distributed gRPC server and clients

The gRPC deployment runs the coordinator and every client as separate
processes. The server owns the global LoRA state and aggregates updates after
the configured buffer fills. Each client trains only on its own CSV files;
client data is not sent to the server. Provide the same configuration profile
to the server and each client so they construct matching base models/adapters.
Client CSVs need a text column (`text`, `sentence`, or `content`) and a label
column (`label` or `labels`).

Both distributed roles use the main project entry point:

```bash
python -m aes_fedlora.main --mode server --profile cpu_research.yaml \
  --bind-address 0.0.0.0:50051
python -m aes_fedlora.main --mode client --profile cpu_research.yaml \
  --client-id 0 --server-address 127.0.0.1:50051 \
  --data-path /path/to/client.csv
```

Build the image and start the coordinator:

```bash
docker compose build aes-fedlora-server aes-fedlora-client
docker compose up -d aes-fedlora-server
```

Start a worker with a unique ID. The default local file is
`./client-data/train.csv`; for multiple private client shards, use a Compose
override to mount only that worker's CSV:

```bash
docker compose run --rm \
  -e CLIENT_ID=0 \
  aes-fedlora-client
```

Place client CSVs in `./client-data/`. Client IDs must be unique and fall in
`0..num_clients-1`; keep at least `buffer_size` clients online so an
aggregation can complete. Per-client compute can differ by defining client
services with different Compose resource limits in a local override file. For
example:

```yaml
services:
  client-small:
    extends:
      file: compose.yaml
      service: aes-fedlora-client
    environment:
      CLIENT_ID: "0"
      CLIENT_DATA_PATH: /client-data/train.csv
    volumes:
      - ./client-data/client-0.csv:/client-data/train.csv:ro
    deploy:
      resources:
        limits:
          cpus: "1.0"
          memory: 2G
  client-large:
    extends:
      file: compose.yaml
      service: aes-fedlora-client
    environment:
      CLIENT_ID: "1"
      CLIENT_DATA_PATH: /client-data/train.csv
    volumes:
      - ./client-data/client-1.csv:/client-data/train.csv:ro
    deploy:
      resources:
        limits:
          cpus: "4.0"
          memory: 8G
```

Save this as a separate Compose override and run it alongside the base
configuration, starting one client service per worker. The provided image
installs CPU-only PyTorch; GPU workers need a CUDA-enabled PyTorch image and
matching host drivers.

```bash
docker compose -f compose.yaml -f compose.resources.yaml run --rm client-small
docker compose -f compose.yaml -f compose.resources.yaml run --rm client-large
```

The server container does not mount client data, and each client container
mounts only its assigned CSV. Client dataset caches are kept in that
container's temporary storage; only model downloads use the shared cache
volume. For clients on other machines, connect to the server's reachable host
and published gRPC port (for example `SERVER_ADDRESS=server.example:50051`). The
default Compose setup uses plaintext gRPC and should be limited to a trusted
network. Configure TLS with `SERVER_TLS_CERTIFICATE` and
`SERVER_TLS_PRIVATE_KEY`; mutual TLS is enabled by also configuring
`SERVER_CLIENT_CA_CERTIFICATE` and each client's certificate/key. Server
certificate and key files belong under `./certs/server`, and client CA/client
certificates belong under `./certs/client`; the two directories are mounted
only into their respective containers.

The protobuf contract is in `aes_fedlora/proto/federated.proto`; regenerate
Python stubs after changing it with:

```bash
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. \
  aes_fedlora/proto/federated.proto
```
