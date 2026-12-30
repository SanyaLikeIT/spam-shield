# SpamShield

Local message classification experiments for Linux x86-64. The runtime has separate CPU and CUDA environments. The synthetic training check exercises a gradient update without reading a corpus.

## Quick start

From the repository root, use GNU Make and Python 3 with venv support. Setup installs uv locally and resolves the locked environment using CPython 3.11. The checks run offline after setup.

```fish
make setup
make doctor-cpu
make check
.venv/bin/spamshield --help
make clean-generated
```

For GPU work, run `make setup-cuda` and `make doctor`. The latter requires a compatible NVIDIA driver, CUDA-enabled PyTorch and a visible GPU. It verifies the placement and finiteness of inputs, weights, logits and gradients. Select the CUDA index and CPU thread budget in configs/runtime.toml.

The synthetic check writes .generated/smoke.json. Cleanup preserves unrelated files and refuses symlinks.

## Local provenance

Run `make verify-storage` to push a synthetic payload through pipelines/dvc.yaml, restore it into an empty directory and check SHA-256 digests and the local MLflow record. `make tracking` serves MLflow on [loopback](http://127.0.0.1:5050).

The default private store is ~/.local/share/spamshield. Set SPAMSHIELD_STORE to another private directory outside Git if needed. Its objects directory is the DVC remote. The index contains per-run DVC pointers, manifests and locks. Preserve both when moving experiments. Tracking uses SQLite and records identifiers and numerical measurements only. Fresh installations can run the synthetic check with an empty store.

## English SMS data

Run `make ingest-sms` to fetch [UCI](https://doi.org/10.24432/C5CC84) and [India Spam SMS Classification](https://www.kaggle.com/datasets/junioralive/india-spam-sms-classification). For offline import, put the original archives in a private directory as uci.zip and india.zip and run `.venv/bin/spamshield ingest-sms --local /path/to/archives`. Both paths verify archive and member digests from [the source catalogue](configs/sources/sms.json). Keep messages outside Git.

UCI contributes 5,574 primary rows. Of 2,267 separately collected Indian messages, 57 match UCI after Unicode normalization, case folding and removal of punctuation and spaces, including 18 exact copies. The longest normalized match has six characters. After excluding overlaps, the English screen removes 750 more rows, leaving 769 ham and 691 spam before template grouping. It requires four alphabetic tokens of at least two ASCII letters after removing links and email addresses, then Lingua across all languages with minimum relative distance 0.25. This favors longer messages and may miss code switching. External data is reserved for final evaluation.
