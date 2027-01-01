PYTHON ?= python3
UV := .tooling/bin/uv
CPU := .venv/bin/python
GPU := .venv-cuda/bin/python
export UV_PYTHON_INSTALL_DIR := $(CURDIR)/.runtime
export UV_HTTP_TIMEOUT := 180
export UV_NO_PROGRESS := 1
export MKL_NUM_THREADS := 2
export OMP_NUM_THREADS := 2
export OPENBLAS_NUM_THREADS := 2
export TOKENIZERS_PARALLELISM := false
export HF_HUB_DISABLE_TELEMETRY := 1
export PYTHONHASHSEED := 42

.PHONY: setup setup-cuda doctor doctor-cpu test lint typecheck smoke clean-generated check
$(UV):
	$(PYTHON) -m venv .tooling
	.tooling/bin/python -m pip --disable-pip-version-check install 'uv==0.14.0'

setup: $(UV)
	UV_PROJECT_ENVIRONMENT=.venv $(UV) sync --locked --extra cpu --python 3.11
	$(UV) pip check --python $(CPU)

setup-cuda: $(UV)
	UV_PROJECT_ENVIRONMENT=.venv-cuda $(UV) sync --locked --extra cuda --python 3.11
	$(UV) pip check --python $(GPU)

doctor:
	$(GPU) -m spamshield doctor --device cuda

doctor-cpu:
	$(CPU) -m spamshield doctor --device cpu

test:
	HF_HUB_OFFLINE=1 $(CPU) -m pytest -q

lint:
	$(CPU) -m ruff check src tests deployment
	$(CPU) -m ruff format --check src tests deployment

typecheck:
	$(CPU) -m mypy

smoke:
	HF_HUB_OFFLINE=1 $(CPU) -m spamshield smoke

check: lint typecheck test smoke

clean-generated:
	$(CPU) -m spamshield clean-generated

export MLFLOW_ENABLE_TELEMETRY := false
export MLFLOW_DISABLE_AGENT_HINT := 1
export DO_NOT_TRACK := 1
export DVC_NO_ANALYTICS := 1
.PHONY: tracking verify-storage
tracking verify-storage:
	$(CPU) -m spamshield $@

.PHONY: ingest-sms ingest-email ingest-toxicity
ingest-sms ingest-email ingest-toxicity:
	$(CPU) -m spamshield $@

.PHONY: data audit audit-splits
data:
	$(CPU) -m spamshield ingest-sms $(if $(LOCAL_DATA),--local "$(LOCAL_DATA)/sms")
	$(CPU) -m spamshield ingest-email $(if $(LOCAL_DATA),--local "$(LOCAL_DATA)/email")
	$(CPU) -m spamshield ingest-toxicity $(if $(LOCAL_DATA),--local "$(LOCAL_DATA)/toxicity")
	$(CPU) -m spamshield data

audit audit-splits:
	$(CPU) -m spamshield $@

.PHONY: classical
classical:
	$(CPU) -m spamshield classical

.PHONY: tune
tune:
	$(CPU) -m spamshield tune

.PHONY: calibrate
calibrate:
	$(CPU) -m spamshield calibrate

export CUBLAS_WORKSPACE_CONFIG := :4096:8
.PHONY: lengths pilot
lengths:
	$(CPU) -m spamshield lengths --download

pilot: doctor
	$(GPU) -m spamshield engine --profile pilot --download $(if $(RESUME),--resume)

.PHONY: minilm
minilm: doctor
	$(GPU) -m spamshield minilm --download

.PHONY: teacher
teacher: doctor
	$(GPU) -m spamshield teacher --download $(if $(RESUME),--resume)

.PHONY: student student-sms student-email
student: student-sms student-email
student-sms student-email: doctor
	$(GPU) -m spamshield student --task $(@:student-%=%) --download $(if $(RESUME),--resume)

.PHONY: distill
distill: doctor
	$(GPU) -m spamshield distill --download $(if $(RESUME),--resume)

.PHONY: roberta
roberta: doctor
	$(GPU) -m spamshield roberta --download $(if $(RESUME),--resume)

.PHONY: xlm xlm-english xlm-pooled xlm-compare
.NOTPARALLEL: xlm student
xlm: xlm-english xlm-pooled xlm-compare
xlm-english xlm-pooled: doctor
	$(GPU) -m spamshield xlm --mode $(@:xlm-%=%) --download $(if $(RESUME),--resume)
xlm-compare: doctor
	$(GPU) -m spamshield xlm --mode compare

.PHONY: active
active:
	$(CPU) -m spamshield active

.PHONY: stress
stress: doctor
	$(GPU) -m spamshield stress

.PHONY: onnx
onnx: doctor
	$(GPU) -m spamshield onnx

.PHONY: registry models
registry models:
	$(GPU) -m spamshield $@

.PHONY: benchmark
benchmark: doctor
	$(GPU) -m spamshield benchmark

.PHONY: api api-cuda
api:
	$(CPU) -m spamshield api
api-cuda:
	$(GPU) -m spamshield api

.PHONY: migrate sync-results test-postgres test-postgres-research
migrate sync-results:
	$(CPU) -m spamshield.database $@

test-postgres:
	$(CPU) -m pytest -q tests/postgres.py::test_persistence

test-postgres-research:
	$(CPU) -m pytest -qs tests/postgres.py::test_research_sync

.PHONY: ui-setup ui ui-check ui-e2e
ui-setup:
	npm --prefix frontend ci --ignore-scripts --no-audit --no-fund

ui:
	npm --prefix frontend run dev

ui-check:
	npm --prefix frontend run lint
	npm --prefix frontend run typecheck
	npm --prefix frontend test
	npm --prefix frontend run build

ui-e2e:
	npm --prefix frontend run e2e

.PHONY: analytics
analytics: doctor
	$(GPU) -m spamshield.analytics

.PHONY: reference
reference:
	$(CPU) -m spamshield.drift

.PHONY: monitoring
monitoring:
	$(CPU) -m spamshield.monitor

.PHONY: test-monitoring
test-monitoring:
	$(CPU) -m pytest -qs tests/monitoring.py::test_live_monitoring

.PHONY: drift-check
drift-check:
	$(CPU) -m pytest -qs tests/monitoring.py::test_stationary_samples

.PHONY: load
load:
	bash deployment/load.sh

.PHONY: notebook
notebook: doctor
	$(GPU) -m spamshield notebook

.PHONY: freeze evaluate export-final verify-public verify-report
freeze: doctor audit-splits
	$(GPU) -m spamshield freeze

evaluate: doctor
	$(GPU) -m spamshield evaluate $(if $(REPEAT),--repeat)

export-final verify-public:
	$(CPU) -m spamshield $@

verify-report:
	$(CPU) -m spamshield verify-report --all

.PHONY: reproduce reproduce-all compare-replay
reproduce: doctor-cpu check verify-storage verify-public clean-generated

reproduce-all:
	$(CPU) deployment/reproduce.py $(if $(filter 1,$(RESUME)),--resume,--fresh) $(if $(STOP_AFTER),--stop-after "$(STOP_AFTER)")

compare-replay:
	$(CPU) deployment/compare_replay.py
