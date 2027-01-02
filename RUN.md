# Running SpamShield

Run commands from the repository root on Linux x86-64. Shell examples use fish. Install GNU Make, Python 3 with venv and pip, Node.js 24 or 26 and npm. Setup uses project-local uv, CPython 3.11 and [locked Python dependencies](uv.lock). The UI uses [npm ci](frontend/package-lock.json).

The reference laptop had an i7-12650H, 16 GiB RAM and an RTX 4060 Laptop with 8 GiB VRAM. A completed research store occupied 32 GiB. Allow additional room for environments, download caches, at least 20 GiB of notebook scratch space and optional Docker images. The [runtime](configs/runtime.toml) uses seed 42, two CPU threads and CUDA device 0.

## CPU checks and static demo

```fish
make setup ui-setup
make reproduce
make ui-check
env SPAMSHIELD_REPORT_ONLY=1 CHROMIUM=(command -v chromium) make ui-e2e
make ui
```

Open [Analytics](http://127.0.0.1:5173/#analytics). The browser check needs a local Chromium executable. Stop the UI with Ctrl+C before starting another server on its port.

`make reproduce` runs CPU diagnostics, Ruff, mypy, pytest, synthetic training, a DVC restore and MLflow check, public verification and targeted cleanup. `make verify-public` validates the frozen results without local data. `.venv/bin/python -m deployment.evidence` checks the published replay receipt. CI also builds images and runs a synthetic CPU stack.

## Full reproduction

Use a compatible NVIDIA driver and CUDA-enabled PyTorch. The locked GPU environment uses CUDA 12.8. The diagnostics check real matrix operations, device placement and gradients. Neural training and bulk inference require CUDA. Sparse models, data preparation and explicit ONNX CPU comparisons use the CPU.

After CPU setup, review the [source terms](#data-and-licenses) and choose a new private directory outside Git. Keep the printed path for recovery. Downloads require access to the data hosts, pinned model revisions and the notebook's pinned training code.

```fish
make setup-cuda
make doctor
set -gx SPAMSHIELD_STORE (mktemp -d "$HOME/spamshield-replay.XXXXXXXX")
echo $SPAMSHIELD_STORE
make reproduce-all
.venv/bin/python -m deployment.evidence --record
make verify-report
```

The [runner](deployment/reproduce.py) refuses nonempty stores in fresh mode. It imports and audits all six corpora, checks grouped splits, fits sparse models and 36 Optuna trials, calibrates scores and selects review policies. It runs both MiniLM encoders, BERT, supervised and distilled DistilBERT, RoBERTa and both XLM-R regimes. It also runs active learning, robustness tests, ONNX parity, registry construction, benchmarking, analytics and the SMS notebook.

The evaluator verifies the [freeze](configs/freeze.json) before scoring the holdouts. It marks this run as a repeat. `replay/comparison.json` lists differences against the [published reports](results/results.json). Splits, decision digests and counts must match exactly. The absolute numerical tolerance is 0.00002. Different hardware can change floating-point results. Inspect mismatches before using the models. Timing and memory vary between runs.

The [reference replay](results/reproduction.json) took about 2 h 15 min across 29 steps. Its aggregate receipt binds the code, configuration, dependencies, device, reports and comparison. `--record` writes a new receipt only to the private store.

### Recovery

In the same shell, run `make reproduce-all RESUME=1`. In another shell, first set `SPAMSHIELD_STORE` to the saved absolute path. The default store is `~/.local/share/spamshield`. Keep copies of the entire store, including `objects`, `index`, `reports`, MLflow, training checkpoints and `replay`.

Use `make reproduce-all STOP_AFTER=audit-splits` in a new store for a controlled stop. Resume verifies the completed steps, software, device and files against `replay/state.json`. A neural run can restore the last valid checkpoint. An interrupted notebook restarts in isolation. Inspect the failed step's private log and restore damaged files from backup or use another empty store.

`make verify-report` checks local reports against MLflow and DVC. Each final run has `reports/<run_id>/final` and `summary` directories. `make tracking` serves the local tracker on port 5050. Run `.venv-cuda/bin/python -m pytest -qs tests/recovery.py` with the prepared SMS data and DistilBERT to test termination, checkpoint corruption and exact recovery.

### SMS notebook and optional Kaggle import

`make notebook` executes [sms.ipynb](notebooks/sms.ipynb) locally on CUDA. It downloads UCI SMS and pinned backbones, calls the training CLI, recovers the supervised student at update 100 and verifies three restored models on dev. The reference run used the laptop GPU.

For an optional private Kaggle GPU run, first check quota, data permissions and internet access. Import just the clean notebook, start a fresh GPU session and run all cells. Keep the printed `SMS_MANIFEST_SHA256` separately. Download only `sms.json` and the `teacher`, `student` and `distilled` safetensors files into a private directory. After local SMS preparation, use the actual path and digest with the following command.

```fish
.venv-cuda/bin/spamshield verify-notebook --origin kaggle --folder "$OUTPUT_DIR" --sha256 "$SMS_MANIFEST_SHA256"
```

The verifier checks provenance, checksums, split membership and CUDA predictions. The AP tolerance is 0.001. A separate hosted verification record leaves the required local replay intact.

## Live demo

Use the same store as the completed run in both terminals. Start `make api-cuda` for CUDA and CPU models, or `make api` for CPU only. In the other terminal start `make ui`. Visit [Analyze](http://127.0.0.1:5173/) or inspect the [API schema](http://127.0.0.1:8000/openapi.json). If the registry is missing, Analytics remains available.

```fish
echo '{"task":"sms","model":"selected","device":"cpu","message":{"language":"en","text":"The library opens at nine."}}' | .venv/bin/spamshield predict
```

Batch review accepts UTF-8 CSV with `text` and optional `id`, up to 1 MiB, 1,000 records and 16,384 characters per message. Join `scores.csv` and `decisions.csv` by `row_id` within one import. Neither file includes messages or supplied IDs. Clear the session when done.

Optional native PostgreSQL uses a private `SPAMSHIELD_DATABASE_URL`. Run `make migrate` before `make sync-results`. Saving decisions requires explicit consent and a private deletion key. Clearing a session leaves saved decisions intact. Test with `make test-postgres test-postgres-research` and the path to the PostgreSQL server binaries in `PG_BIN`.

Stop native servers before running `env CHROMIUM=(command -v chromium) SPAMSHIELD_TEST_CUDA=1 make ui-e2e`. Playwright starts the API and built UI. Omit the CUDA variable for CPU inference.

## Docker and monitoring

Use Docker Compose with Buildx and a fresh local project for the first import. Rootless Docker was tested. The container users need read access to the public files in `monitoring/` and `deployment/prometheus.yml`. A normal checkout with umask 022 supplies it. Stop native services first. Stream only the verified inference files from the prepared store. Skip the import on restart with the same named volume.

```fish
docker compose --profile light config --quiet
docker compose --profile light build cpu postgres frontend
.venv/bin/python deployment/export_models.py | docker compose --profile tools run --rm --no-deps -T import-models
docker compose --profile light up --no-build --wait --wait-timeout 160
python3 deployment/smoke.py light
make load
docker compose --profile light down
```

The smoke check restarts PostgreSQL and the API and tests a backup in a temporary database. Use an isolated demo stack. MLflow on 5050 uses a separate volume. Shutdown preserves volumes. `make load` needs k6. With four clients, a 10 s warmup, a 30 s run and limits of two CPUs and 4 GiB, the linear SMS model handled 8,851 requests at 294.9/s with zero errors, p50 2.58 ms and p95 4.67 ms. This measures a warm, single-model workload.

After the light build, use NVIDIA CDI for the GPU profile. Both profiles share loopback ports 8000 and 5173. Run only one at a time.

```fish
docker compose --profile gpu --profile monitoring config --quiet
docker compose --profile gpu build cuda
docker compose --profile gpu --profile monitoring up --no-build --wait --wait-timeout 160
python3 deployment/smoke.py gpu --monitoring
docker compose --profile gpu --profile monitoring down
```

While running, open [Grafana](http://127.0.0.1:3000/d/spamshield/spamshield-operations) or [Prometheus](http://127.0.0.1:9090/). For native monitoring, point `PROMETHEUS_HOME` and `GRAFANA_HOME` to unpacked Prometheus 3.13.7 and Grafana OSS 13.4.1. Start `make monitoring` beside the API. With services stopped, run `make drift-check test-monitoring` with Chromium and the SMS registry.

Each window of 256 predictions provides about 26 samples per uniform score bin. Smaller windows wait. An alert fires when two consecutive windows reach both PSI ≥ 0.25 and Jensen–Shannon divergence ≥ 0.08 bits. The stationary simulation peaked at 0.0223 bits or less. One normal window clears an alert. Check labels before drawing conclusions about accuracy.

## Data and licenses

[Source metadata](results/sources.json) records authors, links, license terms, hashes, transformations and exclusions. [Backbone revisions](configs/models.json) and [split digests](configs/splits.json) pin the other inputs. Keep texts, private reports and weights local.

| Task | Primary | External | Train / dev / test / external |
| --- | --- | --- | --- |
| [SMS](configs/sources/sms.json) | UCI SMS Spam Collection, CC BY 4.0 | India Spam SMS Classification, MIT | 3,344 / 1,115 / 1,115 / 1,460 |
| [Email](configs/sources/email.json) | Labeled Enron-Spam, local research only | SpamAssassin, offline filtering tests only | 22,590 / 7,530 / 7,531 / 5,294 |
| [Toxicity](configs/sources/toxicity.json) | TextDetox, OpenRAIL++ tag and upstream terms | ToxicChat 0124 test, CC BY-NC 4.0 | 9,000 / 3,000 / 3,000 / 5,083 |

The SMS language filter favors longer English messages. All 9,269 SH emails were quarantined due to shared SpamAssassin provenance. Never send these corpora to live mail systems or attempt to identify users. Template grouping cannot rule out hidden translations or paraphrases.

For local import, set `LOCAL_DATA` to the parent directory of `sms`, `email` and `toxicity` before the full run. Use `uci.zip` and `india.zip`, the 14 original mail archives, and the three pinned Parquet files plus ToxicChat CSV and `toxicity.json`. The model downloads and isolated notebook still require network access.
