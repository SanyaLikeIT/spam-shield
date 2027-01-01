# SpamShield

Local message classification experiments for Linux x86-64. The runtime has separate CPU and CUDA environments. The synthetic check writes the outcome of a gradient update to .generated/smoke.json. Cleanup preserves unrelated files and refuses symlinks.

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

Run `make verify-storage` to push a synthetic payload through pipelines/dvc.yaml, restore it into an empty directory and check SHA-256 digests and the local MLflow record. `make tracking` serves MLflow on [loopback](http://127.0.0.1:5050).

The default private store is ~/.local/share/spamshield. Set SPAMSHIELD_STORE to another private directory outside Git if needed. Its objects directory is the DVC remote. The index contains per-run DVC pointers, manifests and locks. Preserve both when moving experiments. Tracking uses SQLite and records identifiers and numerical measurements only. Fresh installations can run the synthetic check with an empty store.

## English SMS data

Run `make ingest-sms` to fetch [UCI](https://doi.org/10.24432/C5CC84) and [India Spam SMS Classification](https://www.kaggle.com/datasets/junioralive/india-spam-sms-classification). For offline import, put the original archives in a private directory as uci.zip and india.zip and run `.venv/bin/spamshield ingest-sms --local /path/to/archives`. Both paths verify archive and member digests from [the source catalogue](configs/sources/sms.json). Keep messages outside Git.

UCI contributes 5,574 primary rows. Of 2,267 separately collected Indian messages, 57 match UCI after Unicode normalization, case folding and removal of punctuation and spaces, including 18 exact copies. The longest normalized match has six characters. After excluding overlaps, the English screen removes 750 more rows, leaving 769 ham and 691 spam before template grouping. It requires four alphabetic tokens of at least two ASCII letters after removing links and email addresses, then Lingua across all languages with minimum relative distance 0.25. This favors longer messages and may miss code switching. External data is reserved for final evaluation.

## English email data

Run `make ingest-email` for the [raw labeled Enron-Spam release](https://www2.aueb.gr/users/ion/data/enron-spam/) and the [SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/). Offline import uses `.venv/bin/spamshield ingest-email --local /path/to/archives` with the original 14 filenames in [the inventory](configs/sources/email.json). Each collection digest covers its ordered archive metadata. Keep all mail local. [SpamAssassin's terms](https://spamassassin.apache.org/old/publiccorpus/readme.html) prohibit live mail testing. The Enron-Spam README provides no general redistribution license.

The primary collection has six legitimate Enron sources and three added spam archives (52,076 files). The [collection paper](https://www2.aueb.gr/users/ion/docs/ceas2006_paper.pdf) identifies SH as a mixture containing SpamAssassin. Quarantine all 9,269 SH files, including 1,492 byte matches in the external corpus. The external release has 6,046 messages across easy and hard ham, spam and the corrected spam_2. Exclude control files and obsolete releases.

Only the subject and visible body enter the text field. The reader skips attachments and quoted history and filters source markers and contact details. Separate hashed references support thread grouping. The English screen uses the first 1,000 cleaned characters. Filters can miss obfuscated content or drop short replies. These historical collections still differ in topics, dates and senders.

Before template grouping this leaves 38,697 primary messages (17,630 ham, 21,067 spam) and 5,309 external messages (3,536 ham, 1,773 spam), with zero byte matches to the retained primary archives.

## Multilingual toxicity

Run `make ingest-toxicity`. For offline import, copy [toxicity.json](configs/sources/toxicity.json) into a private directory with the three pinned Parquet files and the ToxicChat CSV using their original basenames. Run `.venv/bin/spamshield ingest-toxicity --local /path/to/archives`. Both paths verify the files against the catalogue and store receipts in local DVC.

[TextDetox](https://huggingface.co/datasets/textdetox/multilingual_toxicity_dataset) supplies 5,000 comments each in English, Spanish and German, balanced by the published binary toxic label. Its language partitions have no official train/test assignment. The OpenRAIL++ tag accompanies a compilation with different source terms and annotation guidelines. Keep the data and weights local. See the catalogue for attribution and limits on reuse.

The English-only [ToxicChat 0124 test set](https://huggingface.co/datasets/lmsys/toxic-chat) has 5,083 user prompts and no normalized matches to these partitions. Use the supplied toxicity label for noncommercial evaluation, with no attempt to identify users. The [collection method](https://arxiv.org/abs/2310.17389) uses independently collected conversations and assisted annotation. Topic, prevalence and annotation differences limit comparisons to social media. String matching cannot rule out hidden translations.

## Reproducible partitions

`make data` obtains the sources, builds grouped splits and checks [their fixed digests](configs/splits.json). For an offline rebuild, use `make data LOCAL_DATA=/path/to/archives` with sms, email and toxicity subdirectories as described above. Run `make audit` for aggregate integrity counts and `make audit-splits` to repeat grouping and verify DVC restores, file digests and assignments.

Group fingerprints use NFKC, case folding, whitespace normalization and contact and number masking. Connected components also link mail references, repeated long subjects or bodies and any explicit translation family IDs. These releases supply no translation IDs. Undocumented paraphrases and translations can escape detection. Mixed labels stay together. Exclude groups spanning tasks, conflicting official partitions and components larger than the greater of 50 rows and 1% of the task. Remove external members of groups shared with primary data.

StratifiedGroupKFold balances language and label with seed 42. The first fold is test, the second is dev and the remaining three are train. Official holdouts stay external. A single pinned manifest per task covers the inputs and all assignments. Only train and dev are materialized for model code. The loader rejects test and external access in all development environments, including Kaggle.

| Task | Train | Dev | Test | External |
| --- | ---: | ---: | ---: | ---: |
| SMS | 3,344 | 1,115 | 1,115 | 1,460 |
| Email | 22,590 | 7,530 | 7,531 | 5,294 |
| Toxicity | 9,000 | 3,000 | 3,000 | 5,083 |

One broad email group accounted for 1,046 excluded messages. Another 15 external messages shared groups with primary mail. Each retained group belongs to one partition.

## Classical baselines

After data preparation, run `make classical` on CPU. Three-fold validation stays inside train. Each fold learns sparse float32 TF-IDF features with at most 24,000 terms per block, shared only within that fold. Spam models use word 1–2 grams, character 3–5 grams within word boundaries, or both. Toxicity uses character features. The 4,096-character cap affected 1,050 of 22,590 training emails.

| Task and metric | Grouped mean ± fold SD | Row-random mean | Random validation rows sharing a training group | Grouped winner |
| --- | ---: | ---: | ---: | --- |
| SMS AP | 0.9845 ± 0.0025 | 0.9871 | 359 | Character LinearSVC |
| Email AP | 0.9992 ± 0.0002 | 0.9993 | 7,716 | Combined LinearSVC |
| Toxicity macro-F1 | 0.8507 ± 0.0086 | 0.8548 | 436 | Character LinearSVC |

Spam selection uses average precision (AP). Toxicity uses the unweighted language mean of two-class macro-F1 at the native decision boundary in each fold. A tied margin selects class zero. Grouped folds had zero shared validation rows. Fold dispersion describes variation across three folds. These internal estimates can be optimistic, especially for historical mail collected from different sources. Local DVC stores the comparisons, grouped out-of-fold margins and verified JSON models.

Run `make tune` to complete or resume [the Optuna grid](configs/search.json). Each task needs 12 completed configurations on the same three grouped training folds with seed 42. A maximum of 15 attempts allows retries after interruptions. For a restart check run `.venv/bin/spamshield tune --task sms --stop-after 2` before the full search. The private studies directory holds SQLite state, verified out-of-fold scores and trial timings. Changes to the inputs, software, code or design start a separate study.

The fixed reference is LinearSVC with both feature blocks, C = 1, min_df = 2 and unmasked text. Compare one change at a time. Smoothing contrasts use MultinomialNB with alpha = 1 as their reference. The search and paired fold differences use the same task metrics as the grouped baselines. Small gains from searching the same folds may reflect selection bias.

Across the 12 trials per task, grouped AP reached 0.98455 with masked SMS (+0.00112) and 0.99921 with balanced email class weights (+0.000008). Toxicity reached mean macro-F1 of 0.85248 (+0.00168) at C = 0.25, with AP of 0.93241. All three used LinearSVC with both blocks. Changes are relative to the fixed reference.

`make calibrate` compares probability mappings on grouped out-of-fold training scores and chooses by cross-fitted Brier loss. SVM margins require Platt scaling. For binary logits, compare the ordinary sigmoid with Platt and temperature scaling. Local DVC reports include ten equal-width reliability bins, ECE, charts and sensitivity to omitting one dev fold.

For spam, choose the dev threshold with highest recall among cutoffs yielding at least 30 flags and precision of at least 98%. Disable automatic flags if none qualifies. Use the highest review threshold up to the flag cutoff that captures at least 95% of positives in total. Ties at either threshold take the higher action. Toxicity uses review only, targeting 90% recall per language. With no dev positives, route all items to review. These are development targets with no guarantee on unseen inputs.

## CUDA experiments

Run `make lengths` and `make pilot` to verify [pinned inputs](configs/models.json) and train DistilBERT on up to 32 SMS per class. Add `RESUME=1` to restore a matching private checkpoint. Eight of ten grouped folds supply gradients, one supports early stopping by mean language AP and one stays separate for calibration. FP16 training accumulates eight dynamically padded pairs. A CUDA memory failure triggers a retry with gradient checkpointing and 16 single examples per update.

Right truncation at 128 tokens affected 4 of 3,344 training SMS with BERT or DistilBERT and 7 with RoBERTa. Email uses DistilBERT's 512-token limit to preserve more context. This still cut 2,778 of 22,590 emails. For XLM-R, raising the limit from 128 to 192 reduced truncated training comments from 71 to 11 of 9,000. Offline CI uses tiny random BERT and DistilBERT fixtures with a local vocabulary.

Run `make minilm` for frozen CUDA embeddings with separate L2 logistic heads. English MiniLM uses 128 tokens for SMS and 256 for email. Multilingual MiniLM uses 128. On toxicity dev, mean language AP was 0.849 for MiniLM and 0.715 for character TF-IDF with English-only training, calibration and thresholds. With three-language supervision, character TF-IDF reached 0.929 and MiniLM reached 0.915 on the same groups.

Run `make teacher`, `make student`, `make distill` and `make roberta` in order. The SMS teacher cache covers 2,674 training rows with raw logits in `[ham, spam]` order. Supervised and distilled students share initial weights and 336 batches. Distillation uses temperature 2 and equal weights on cross-entropy and scaled KL. Its AP change was −0.0029 (paired 95% interval −0.0072 to +0.0005 across 1,000 group bootstrap draws).

On SMS dev, RoBERTa reached AP 0.9884, followed by supervised DistilBERT (0.9843), distilled DistilBERT (0.9814) and BERT (0.9806). RoBERTa flagged 142 spam and 2 ham. Reducing its token limit from 128 to 64 changed one decision. Training took 98.9 seconds on an RTX 4060 Laptop versus 48.6 seconds for supervised DistilBERT.

The independent email student reached dev AP 0.9997. Resume one domain with `make student-sms RESUME=1` or `make student-email RESUME=1`.

Run `make xlm` to fit XLM-R and replay both checkpoints. On the same toxicity dev groups, mean language AP was 0.890 with English-only training and 0.963 with three-language supervision (0.986 English, 0.945 Spanish, 0.958 German). The latter used 7,200 training examples and 900 updates versus 2,400 and 300 for English transfer.

Run `make active` to simulate paid labels on training templates. Each paired run starts with the same 32 random queries. It refits a balanced logistic model on hashed character features up to 512 unique queries. DVC stores the query order, per-language and pooled scores, and charts of AP and recall at 0.5 (mean ± one sample SD over seeds 17, 42 and 73). At 512 queries, entropy versus random reached inner-validation AP of 0.948 versus 0.908 on SMS, 0.969 versus 0.982 on email, and 0.821 versus 0.810 averaged over toxicity languages. The small toxicity gain came with lower mean recall and wider variation across seeds.

## Explanations and robustness

Run `make stress` after calibration and training. TF-IDF effects plus the intercept reconstruct the raw margin (class log differences for NB). For probabilities, the local implementation computes [exact SHAP](https://shap.readthedocs.io/en/latest/generated/shap.ExactExplainer.html) over up to six contiguous spans with empty text as baseline. [LIME](https://lime-ml.readthedocs.io/en/latest/lime.html#lime.lime_text.LimeTextExplainer) fits cosine-weighted ridge to the same deletion patterns and reports local error. Transformer probes measure the probability drop after masking each of up to 12 tokens individually. Grouping and artificial inputs affect the results. Masking measures sensitivity and cannot establish causation.

With dev policies held fixed, swapping two interior letters in one word reduced mean language AP for pooled XLM-R by 0.0050 (95% interval −0.0089 to −0.0013 over 1,000 paired template bootstrap draws). The other edits replaced one letter by its fullwidth form or doubled a space. On 120 synthetic identity-mention pairs across eight contexts and three languages, the tuned linear toxicity model changed 21 review decisions and XLM-R changed none. These few phrases cannot establish fairness across populations.

## Local ONNX bundles

After SMS training and calibration, run `make onnx`. Local DVC bundles include the sparse vectorizer or pinned tokenizer, graph hashes, input types, label order, calibration, policies and provider profiles. Dynamic INT8 quantizes matrix weights per channel. CUDA FP16 uses half-precision weights with float outputs. The CPU and GPU environments lock separate ONNX Runtime 1.26 builds for [CUDA 12 compatibility](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

With [preset limits](configs/onnx.json), both CUDA FP16 students retained all 1,115 dev decisions and reduced each graph from 267.9 to 134.0 MB. CPU INT8 used 139.1 MB and changed two supervised and eight distilled decisions. The distilled INT8 peak probability error exceeded 0.20. Both CPU FP32 students also missed one more spam at the fixed review threshold. These three variants remain research-only. The sparse CPU graph changed one decision despite probability differences below 3 × 10⁻¹⁵.

## Local prediction

After the research runs, use `make registry` to verify and prepare versioned models outside Git. List them with `make models`. The CLI reads JSON on standard input and loads one model at a time. This example uses a synthetic message.

```fish
echo '{"task":"sms","model":"selected","device":"cpu","message":{"language":"en","text":"The library opens at nine."}}' | .venv/bin/spamshield predict
```

Choose the device explicitly. Use `.venv-cuda/bin/spamshield` for CUDA, including MiniLM. The label uses a 0.5 cutoff while the action follows the versioned task and language policy. A missing model or unsupported device stops the request. Optuna alternatives that were only fitted within folds are available in the comparison reports.

Run `make benchmark` with the full registry. Each process times one cold prediction including verification and loading after imports and device setup. Three warmups precede 30 individual predictions and 12 batches of eight per model and device. Timing includes preprocessing, transfer, synchronization and policy evaluation. The report records hardware, thread count, synthetic input digests, graph or weight bytes, parameter counts, process peak RSS and sampled GPU memory. Sampling can miss short peaks.

## Local HTTP API

Use `make api` for CPU or `make api-cuda` for both devices. The server binds to `127.0.0.1:8000`. Open the [OpenAPI schema](http://127.0.0.1:8000/openapi.json) or inspect `/health`, `/ready`, `/models` and `/results/{task}`. Results expose numeric synthetic benchmarks. Readiness requires a locally available model.

POST the CLI JSON to `/predict`. Wrap up to 1,000 requests in `items` for `/batch`. Send a single `message` plus two to eight distinct `choices` (task, model and device) for `/compare`. Add one supported `method` to a prediction request for `/explain`. Requests allow 2 MiB and 16,384 characters per message. One worker handles inference in order. At most seven requests can wait for up to two seconds. A full queue, expired wait or stalled worker returns 429. A 120-second deadline returns 504 and the slot stays occupied until the computation finishes. Only the local UI on port 5173 may make cross-origin requests.

## Manual review

POST raw UTF-8 CSV as `text/csv` to `/review/import?task=sms&language=en&model=selected&device=cpu`. Include a `text` column and optionally `id`. Limits are 1 MiB, 1,000 data records and 16,384 characters per message. The API discards the original ID and retains only predictions and review state in memory. Policy review cases come first, then proximity to 0.5 within each group.

Send the returned session in `X-Review-Session`. GET `/review` for state, POST `/review/action` with `action` and `row_id` for accept, skip or correct (also include the new `label`). Undo and reset take only the action. GET `/review/export/scores.csv` and `/review/export/decisions.csv`. Join on `row_id` within one import. `row_number` counts data records from 1, including quoted multiline fields as one record. DELETE `/review` clears the session. Up to 32 sessions expire after 30 minutes idle.

For optional local PostgreSQL storage, set `SPAMSHIELD_DATABASE_URL` privately, run `make migrate` and optionally `make sync-results` after benchmarking. Only POST `/review/save` with `{"consent":true}` and a fresh random 32-character lowercase hex `X-Review-Key` saves a snapshot of completed decisions. Keep that key for DELETE `/review/saved`, even after session expiry. Clearing a session leaves saved snapshots intact. No training uses them. Run `make test-postgres` with server tools in `PG_BIN` or available via `pg_config`. Run `make test-postgres-research` with complete local benchmarks.

## Local workspace

Run `make ui-setup ui-check` with Node.js 24 or 26. Start `make api` or `make api-cuda` in one terminal and `make ui` in another. Visit [SpamShield](http://127.0.0.1:5173). The first prediction uses a synthetic SMS. Choose a model and device, try a comparison, or open Batch review. The timer shows server computation, including any model load. Comparisons show total elapsed time.

After the build, stop both servers. Run `env CHROMIUM=(command -v chromium) SPAMSHIELD_TEST_CUDA=1 make ui-e2e` in fish with the prepared model registry. Playwright starts the API and preview automatically. Omit the CUDA variable for CPU inference.

## Recorded analytics

Open [Analytics](http://127.0.0.1:5173/#analytics) with just the frontend running. The client verifies the aggregate file against its SHA-256 before displaying it. The development view compares calibrated probabilities on identical language slices, with 95% percentile intervals from 1,000 whole-template bootstrap samples. The precision–recall explorer moves in 1% steps. AP uses all scores. Length errors and macro F1 use a fixed 0.5 cutoff. No exploratory control changes live policies.

Run `make analytics` after registry preparation, benchmarking and active learning to recompute the development snapshot under the private store’s replay directory. Neural inference runs on CUDA, sparse models on CPU and ONNX on their declared providers for parity. Long development emails follow each model’s original preprocessing limits. Timings and peak memory come from separate synthetic benchmarks. Active learning uses inner validation. Switch to Test to see fixed decisions and the read-only 50% matrix. The development slider is unavailable on Test. Run `env SPAMSHIELD_REPORT_ONLY=1 CHROMIUM=(command -v chromium) make ui-e2e` to check the built report without the API.

## Local monitoring

The API exposes `/metrics`. Set `PROMETHEUS_HOME` and `GRAFANA_HOME` to the unpacked directories of [Prometheus 3.13.7](https://prometheus.io/download/) and [Grafana OSS 13.4.1](https://grafana.com/grafana/download?edition=oss&platform=linux). Run `make monitoring` next to the API. The [viewer dashboard](http://127.0.0.1:3000/d/spamshield/spamshield-operations) is provisioned automatically. Both servers listen on loopback. Stop these services and the API before `make test-monitoring`, which uses Chromium and the local SMS registry.

Run `make reference` after regenerating analytics to bind dev histograms to the split and model versions. Unmatched predictions are counted separately. Each scored prediction contributes once, including each model in a comparison. Explanations do not add observations. Length bins end at 80, 160 and 320 characters, digit bins at 0, 3 and 8 digits, then overflow. Language order is English, Spanish, German. Scores use ten equal-width bins.

Non-overlapping windows of 256 predictions avoid double-counting and give about 26 samples per uniform score bin. Smaller windows wait. Half-count smoothing handles zeros. Require both PSI ≥ 0.25 and Jensen–Shannon divergence ≥ 0.08 bits in two consecutive windows to limit noisy alerts. These are local investigation thresholds. In `make drift-check`, 1,000 multinomial draws per reference histogram gave a maximum divergence of 0.0223 bits or less. This simulation assumes independent draws. One normal window clears the signal. Alerts expire after 30 minutes without a new window. Verify labeled outcomes before concluding that quality has changed.

## Local containers

Use recent Docker Compose on Linux x86-64. Choose a fresh Compose project, stop native services on the same ports and prepare the local registry first. Images contain code and dependencies only. The offline importer verifies assets on the host and streams them into a new volume. The API mounts it read-only. Do not pipe an untrusted archive into this service.

```fish
docker compose --profile light config --quiet
docker compose --profile light build cpu postgres frontend
.venv/bin/python deployment/export_models.py | docker compose --profile tools run --rm --no-deps -T import-models
docker compose --profile light up --no-build --wait --wait-timeout 150
python3 deployment/smoke.py light
make load
docker compose --profile light down
```

Open [the UI](http://127.0.0.1:5173). PostgreSQL accepts local peer authentication on a shared Unix socket. MLflow on 5050 has a separate tracking volume. The smoke check restarts the database and API, restores a logical backup to a temporary database and deletes its synthetic decision. Use it only with an isolated demo stack. Shutdown keeps named volumes. Skip the import when restarting with the same models.

With NVIDIA CDI and a CUDA 12.8 compatible driver, build `docker compose --profile gpu build cuda` after the light build. Run `docker compose --profile gpu --profile monitoring up --no-build --wait --wait-timeout 150`, then `python3 deployment/smoke.py gpu --monitoring`. This checks CUDA inference, the Grafana dashboard and live Prometheus samples. Shut down with `docker compose --profile gpu --profile monitoring down`. The two API profiles share a port and must run separately.

For browser tests against a running stack use `env SPAMSHIELD_TEST_COMPOSE=1 CHROMIUM=(command -v chromium) make ui-e2e`, adding `SPAMSHIELD_TEST_CUDA=1` for the GPU profile. Native benchmark reports remain in the host store, outside the inference volume.

`make load` requires k6 (tested with 2.4.0). It sends a fixed synthetic SMS to the selected linear model on loopback. Four clients wait 10 ms after each request. Warm up for 10 seconds, then measure for 30 seconds. Limits are under 1% failed predictions and p95 under 100 ms. Immediate rejection initially returned HTTP 429 on 5,237 of 9,449 native requests. With bounded waiting, native passed 8,870 of 8,870 at 295.6 requests/s (p50 2.95 ms, p95 4.23 ms). In rootless Docker, the API passed 8,263 of 8,263 at 275.3 requests/s (p50 3.46 ms, p95 7.37 ms) with a 2 CPU quota, 4 GiB limit and 328 MiB peak cgroup memory. These figures describe a warm, single-model workload on one laptop.

## Reproduce the SMS notebook locally

Run `make notebook` after CUDA setup, data preparation and the SMS teacher and student runs. It executes [sms.ipynb](notebooks/sms.ipynb) on the local GPU in a new private environment. Use Python 3.11+ with pip, network access and at least 20 GiB of scratch space. No Kaggle account is needed. A pinned CLI revision and lock file keep the training implementation fixed. It fetches UCI SMS, BERT and DistilBERT directly, reconstructs the exact train and dev partitions, trains the teacher and paired students, and restarts the supervised student from checkpoint 100.

The verifier checks versions, file hashes, data membership and supervision links. It repeats CUDA inference on all SMS dev rows and allows an absolute AP difference of 0.001 per model. The manifest and trained weights go to local DVC, and MLflow records aggregate metrics. Training inputs and optimizer state stay in temporary private storage.

For a separate manual run, use a fresh working directory outside Git. Keep the printed `SMS_MANIFEST_SHA256` separately. The output folder must contain only `sms.json`, `teacher.safetensors`, `student.safetensors` and `distilled.safetensors`. Run `.venv-cuda/bin/spamshield verify-notebook --folder /path/to/outputs --sha256 DIGEST_FROM_RUN`. For optional private Kaggle runs, check the free quota first and pass `--origin kaggle` when importing. Local and hosted verification records are separate.

## Frozen evaluation

Run `make verify-public` after CPU setup to check the published [aggregates](results/results.json), [sources](results/sources.json), split pins, study versions, quality bounds, bootstrap intervals and test dashboard. No weights or network access are required. The experiment uses one immutable [freeze](configs/freeze.json) and a [protocol](configs/evaluation.json) fixed before the first holdout run. The freeze binds the training code, data versions, checkpoints, calibrations, model limits and thresholds. The original freeze command refuses to overwrite it.

With the complete research store, repeat `make evaluate REPEAT=1`, `make export-final` and `make verify-report`. Each replay gets new IDs and leaves the public snapshot intact. The verifier checks MLflow records and DVC indexes for local experiments and validates final payloads in the private store under `reports/<run_id>/final`. The adjacent `summary` directory contains the chart and aggregate statistics.

Each task's results file separates primary test and external estimates. For spam, the other domain's test population measures transfer of the original model and its thresholds. The 1,000 paired bootstrap draws resample entire template groups. Estimates at 0.5, automatic flags and combined review plus flag have separate confusion counts. An empty bin has no predicted or observed mean. Review workload projections assume fixed conditional rates. Production traffic can differ from every dataset here.

On [SMS](results/sms/results.json), RoBERTa reached AP 0.9919. The word and character SVC reached 0.9887, ahead of the supervised and distilled students. Distillation changed student AP by −0.0029 (paired 95% interval −0.0072 to +0.0006). Both INT8 variants are for research only. The supervised export exceeded the 0.20 maximum probability difference on test (0.2114). The registry records the original dev verdict, and the UI also marks the holdout failure.

On [email](results/email/results.json), DistilBERT scored AP 0.9997 on Enron-Spam and 0.8298 on SpamAssassin, where word logistic regression scored 0.9155. The tuned SVC reached just 45.5% external flag precision. Applying it to SMS gave AP 0.1802. Thresholds chosen for 98% precision on dev offer no production guarantee.

For [toxicity](results/toxicity/results.json), pooled XLM-R averaged 0.9083 macro F1 across languages. German favored the tuned character model by 0.0030. XLM-R achieved 0.6406 on English ToxicChat. In 120 synthetic mention pairs, 21 character-model decisions changed versus zero for pooled XLM-R. This small probe cannot establish fairness.

## Reproduction checks

After CPU setup, `make reproduce` runs offline checks, the synthetic training smoke, a DVC and MLflow round trip and public report verification. For a full run, install both environments and select an empty persistent store outside Git. The pipeline needs network access for pinned backbones and the local SMS notebook. Provide the original archives in `LOCAL_DATA` to avoid fetching the classification datasets again.

```fish
set -gx SPAMSHIELD_STORE (mktemp -d "$HOME/spamshield-replay.XXXXXXXX")
make reproduce-all
.venv/bin/python -m deployment.evidence --record
```

Continue an interrupted run with `make reproduce-all RESUME=1` in the same store. Use `STOP_AFTER=audit-splits` for a controlled interruption. The runner checks the hardware, code, package versions, prior step receipts and report digests before continuing. Fresh mode refuses existing files. The engine restores an interrupted neural step from the latest verified checkpoint. The notebook runs in its own temporary directory and starts over if interrupted.

The final comparison requires identical splits, decision digests and confusion counts. Absolute numerical differences above 0.00002 fail. Inspect `replay/comparison.json` for differences and `replay/state.json` for progress, including the private log hashes. Run `.venv/bin/python -m deployment.evidence` to verify the published receipt on CPU. With the SMS data and DistilBERT snapshot present, run `.venv-cuda/bin/python -m pytest -qs tests/recovery.py` to check termination, corruption handling and exact recovery on CUDA.
