.DEFAULT_GOAL := help
PYTHON ?= $(shell [ -f .venv/bin/python ] && echo .venv/bin/python || echo python3)
UV := $(shell command -v uv 2>/dev/null || { [ -x "$$HOME/.local/bin/uv" ] && echo "$$HOME/.local/bin/uv"; } || echo "")
UV_EXISTS := $(if $(UV),yes,no)
UV_VENV ?= .venv
UV_PYTHON ?= $(UV_VENV)/bin/python
export PYTHONPATH := .

SAFETY_POLICY ?= $(POLICY)
NSA_POLICY ?= $(SAFETY_POLICY)
NSA_MODEL ?= qwen2.5:3b
NSA_PORT ?= 8000
NSA_BACKEND_URL ?=
CCE ?= 1

OLLAMA_MODEL ?= qwen2.5:3b
OUT ?= results/nsa64/ollama-$(subst :,-,$(OLLAMA_MODEL))
TRIALS ?= 20
DEV_SEEDS ?= 7 17 37 73 137
HELDOUT_SEEDS ?= 101 211 307 401 509
HYPOTHESES ?= 2 4 8 16
NOISE ?= 0.0 0.05 0.10 0.20 0.30

define RUN_NSA_SERVER
	@if [ "$(UV_EXISTS)" = "yes" ]; then \
				PYTHONPATH=. $(UV) run --python $(UV_PYTHON) --no-project python scripts/policy_server.py $(1) --model $(NSA_MODEL) --port $(NSA_PORT) $(if $(NSA_BACKEND_URL),--backend-url $(NSA_BACKEND_URL),) $(if $(NSA_POLICY),--policy $(NSA_POLICY),) $(if $(filter 0 false no,$(CCE)),--no-cce,); \
	else \
		PYTHONPATH=. $(PYTHON) scripts/policy_server.py $(1) --model $(NSA_MODEL) --port $(NSA_PORT) $(if $(NSA_BACKEND_URL),--backend-url $(NSA_BACKEND_URL),) $(if $(NSA_POLICY),--policy $(NSA_POLICY),) $(if $(filter 0 false no,$(CCE)),--no-cce,); \
	fi
endef

# Ollama is frequently installed user-locally (no sudo) rather than on PATH.
OLLAMA_BIN := $(shell command -v ollama 2>/dev/null || { [ -x "$$HOME/.local/ollama/bin/ollama" ] && echo "$$HOME/.local/ollama/bin/ollama"; })
OLLAMA_HOST ?= 127.0.0.1:11434

.PHONY: help install install-dev test test-core test-cce build clean \
        demo serve serve-cce serve-ollama serve-nsa-local serve-lmstudio serve-cce-policy \
        serve-ollama-policy serve-lmstudio-policy chat-ollama \
        benchmark benchmark-nsa63 benchmark-nsa64 benchmark-ollama benchmark-research-v1 benchmark-research-v2 benchmark-research-v3 benchmark-research-v4 \
        benchmark-nsa64-ollama benchmark-nsa64-ollama-smoke \
        residency residency-smoke residency-benchmark residency-full \
        benchmark-live evidence research install-harness serve-operating serve-operating-dev test-harness

help: ## Show the supported developer commands
	@printf '\nNSA developer commands\n\n'
	@printf '  make install       Install the runtime package\n'
	@printf '  make install-dev   Install runtime + development dependencies\n'
	@printf '  make test          Run the complete regression suite\n'
	@printf '  make demo          Run the deterministic runtime demo\n'
	@printf '  make serve         Start the NSA Ollama-compatible server\n'
	@printf '  make serve-operating  Start the continuous sensory runtime + local dashboard\n'
	@printf '  make install-harness  Install optional local API/dashboard dependencies\n'
	@printf '  make test-harness     Run the operating harness regression tests\n'
	@printf '  make benchmark     Run the primary NSA 6.4 research benchmark\n  make benchmark-research-v1  Run the falsifiable state/memory research benchmark\n  make benchmark-research-v2  Run the selective persistent-memory benchmark\n  make benchmark-research-v3  Run the temporal canonical-memory benchmark\n  make benchmark-research-v4  Run the temporal semantics/retrieval-attribution benchmark\n'
	@printf '  make research      Validate evidence and run the primary benchmark\n'
	@printf '  make build         Build wheel and source distribution\n\n'

install: ## Install the NSA runtime package
	@if [ "$(UV_EXISTS)" = "yes" ]; then $(UV) venv --python 3.12 --allow-existing $(UV_VENV) && $(UV) pip install --python $(UV_PYTHON) -e '.[ml]'; else $(PYTHON) -m pip install -e .[ml]; fi

install-dev: ## Install runtime and development dependencies
	@if [ "$(UV_EXISTS)" = "yes" ]; then $(UV) venv --python 3.12 --allow-existing $(UV_VENV) && $(UV) pip install --python $(UV_PYTHON) -e '.[ml,dev]'; else $(PYTHON) -m pip install -e '.[ml,dev]'; fi

install-harness: ## Install the optional HTTP dashboard and physical sensor capture dependencies
	@if [ "$(UV_EXISTS)" = "yes" ]; then $(UV) venv --python 3.12 --allow-existing $(UV_VENV) && $(UV) pip install --python $(UV_PYTHON) -e '.[harness,capture]'; else $(PYTHON) -m pip install -e '.[harness,capture]'; fi

test-harness: ## Run local operating API and sensory harness tests
	$(PYTHON) -m pytest -q tests/test_operating_api.py tests/test_region_snapshots.py tests/test_sensory_runtime.py tests/test_experiment_recorder.py

test: ## Run the complete regression suite
	@if [ "$(UV_EXISTS)" = "yes" ]; then $(UV) run --python $(UV_PYTHON) --no-project python -m pytest -q; else $(PYTHON) -m pytest -q; fi

test-core: ## Run public runtime/API regression tests
	@if [ "$(UV_EXISTS)" = "yes" ]; then $(UV) run --python $(UV_PYTHON) --no-project python -m pytest -q tests/test_agent.py; else $(PYTHON) -m pytest -q tests/test_agent.py; fi

test-cce: ## Run CCE/runtime regression tests
	@if [ "$(UV_EXISTS)" = "yes" ]; then $(UV) run --python $(UV_PYTHON) --no-project python -m pytest -q tests -k 'cce or runtime'; else $(PYTHON) -m pytest -q tests -k 'cce or runtime'; fi

build: ## Build wheel and source distribution
	$(PYTHON) -m pip install --upgrade build
	$(PYTHON) -m build

demo: ## Run the deterministic state-aware runtime demo
	$(PYTHON) examples/quickstart.py

# =========================================
# -------------- Serving ------------------
# =========================================
serve: serve-ollama ## Start the default local Ollama server

serve-operating: ## Start the inference-independent NSA operating runtime and dashboard on localhost:8766
	@if [ "$(UV_EXISTS)" = "yes" ]; then PYTHONPATH=. $(UV) run --python $(UV_PYTHON) --no-project python -m nsa.server.operating_api --dimension $${NSA_STATE_DIMENSION:-32} --host $${NSA_HOST:-127.0.0.1} --port $${NSA_OPERATING_PORT:-8766}; else PYTHONPATH=. $(PYTHON) -m nsa.server.operating_api --dimension $${NSA_STATE_DIMENSION:-32} --host $${NSA_HOST:-127.0.0.1} --port $${NSA_OPERATING_PORT:-8766}; fi

serve-operating-dev: ## Same, with auto-restart on code changes, page auto-reload and a session log in logs/operating/
	@if [ "$(UV_EXISTS)" = "yes" ]; then PYTHONPATH=. $(UV) run --python $(UV_PYTHON) --no-project python -m nsa.server.operating_api --dimension $${NSA_STATE_DIMENSION:-32} --host $${NSA_HOST:-127.0.0.1} --port $${NSA_OPERATING_PORT:-8766} --dev; else PYTHONPATH=. $(PYTHON) -m nsa.server.operating_api --dimension $${NSA_STATE_DIMENSION:-32} --host $${NSA_HOST:-127.0.0.1} --port $${NSA_OPERATING_PORT:-8766} --dev; fi

arena: ## Score the sensing-to-thought pipeline on synthetic scenarios (no model, about 15 s) and flag regressions
	@PYTHONPATH=. $(UV) run --python $(UV_PYTHON) --no-project python experiments/arena/arena.py --note "$(NOTE)"

arena-language: ## Same plus real thoughts from a local model, judged by rules (MODEL=qwen2.5:3b)
	@PYTHONPATH=. $(UV) run --python $(UV_PYTHON) --no-project python experiments/arena/arena.py --model $(or $(MODEL),qwen2.5:3b) --note "$(NOTE)"

serve-cce: serve-ollama ## Backwards-compatible CCE server alias

serve-ollama: ## Start the existing OpenAI/Ollama-compatible NSA server
	@if [ "$(UV_EXISTS)" = "yes" ]; then PYTHONPATH=. $(UV) run --python $(UV_PYTHON) --no-project python -m nsa.server.proxy --backend ollama --model $${NSA_MODEL:-qwen2.5:3b} --port $${NSA_PORT:-8000}; else PYTHONPATH=. $(PYTHON) -m nsa.server.proxy --backend ollama --model $${NSA_MODEL:-qwen2.5:3b} --port $${NSA_PORT:-8000}; fi

serve-nsa-local: ## Run the full local NSA cognitive server with System 1 + System 2
	@if [ "$(UV_EXISTS)" = "yes" ]; then PYTHONPATH=. $(UV) run --python $(UV_PYTHON) --no-project python -m nsa.server.proxy --backend transformers --model $${NSA_MODEL:-Qwen/Qwen2.5-3B-Instruct} --system-one-model $${NSA_SYSTEM_ONE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct} --system-one-heartbeat 2.0 --port $${NSA_PORT:-8000}; else PYTHONPATH=. $(PYTHON) -m nsa.server.proxy --backend transformers --model $${NSA_MODEL:-Qwen/Qwen2.5-3B-Instruct} --system-one-model $${NSA_SYSTEM_ONE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct} --system-one-heartbeat 2.0 --port $${NSA_PORT:-8000}; fi

serve-lmstudio: ## Start the OpenAI/LMStudio-compatible NSA server
	@if [ "$(UV_EXISTS)" = "yes" ]; then PYTHONPATH=. $(UV) run --python $(UV_PYTHON) --no-project python -m nsa.server.proxy --backend lmstudio --model $${NSA_MODEL:-qwen2.5:3b} --port $${NSA_PORT:-8000}; else PYTHONPATH=. $(PYTHON) -m nsa.server.proxy --backend lmstudio --model $${NSA_MODEL:-qwen2.5:3b} --port $${NSA_PORT:-8000}; fi

serve-cce-policy: ## Launch Ollama-backed CCE server with optional SAFETY_POLICY=policies/strict.yaml
	$(call RUN_NSA_SERVER,--backend ollama)

serve-ollama-policy: ## Launch Ollama-backed NSA server with optional SAFETY_POLICY=policies/strict.yaml
	$(call RUN_NSA_SERVER,--backend ollama)

serve-lmstudio-policy: ## Launch LM Studio-backed NSA server with optional SAFETY_POLICY=policies/strict.yaml
	$(call RUN_NSA_SERVER,--backend lmstudio)

chat-ollama: ## Start the existing interactive Ollama cognitive demo
	$(PYTHON) experiments/nsa62/interactive_chat.py --backend ollama --model $${NSA_MODEL:-qwen2.5:3b}

# =========================================
# -------------- Benchmarks ---------------
# =========================================
benchmark: benchmark-nsa64 ## Primary research benchmark

benchmark-nsa64: ## Run NSA 6.4 replication/falsification benchmark
	$(PYTHON) experiments/nsa64/falsification_suite.py --trials $${NSA_TRIALS:-20}

benchmark-nsa63: ## Run NSA 6.3 scientific validation suite
	$(PYTHON) experiments/nsa63/scientific_validation_suite.py --backend mock --trials $${NSA_TRIALS:-40}
benchmark-ollama: ## Run canonical live NSA 6.3 Ollama benchmark
	$(PYTHON) experiments/nsa63/scientific_validation_suite.py --backend ollama --model $${NSA_MODEL:-qwen2.5:3b} --trials $${NSA_TRIALS:-20}
benchmark-live: benchmark-ollama ## Backwards-compatible live benchmark alias

benchmark-nsa64-ollama: ## Run the full NSA 6.4 live replication matrix against local Ollama
	@[ -n "$(OLLAMA_BIN)" ] || { echo "ERROR: Ollama is not installed or not on PATH (checked \$$PATH and ~/.local/ollama/bin/ollama)."; exit 1; }
	@curl -sf "http://$(OLLAMA_HOST)/api/tags" >/dev/null 2>&1 || { echo "ERROR: Ollama server not reachable at $(OLLAMA_HOST). Start it with: $(OLLAMA_BIN) serve &"; exit 1; }
	@$(OLLAMA_BIN) list | grep -q "^$(OLLAMA_MODEL)" || { echo "ERROR: $(OLLAMA_MODEL) is not installed. Run: $(OLLAMA_BIN) pull $(OLLAMA_MODEL)"; exit 1; }
	@mkdir -p "$(OUT)"
	@if [ -n "$(UV)" ]; then \
		PYTHONPATH=. $(UV) run python experiments/nsa64/replication_matrix.py \
			--backend ollama --models $(OLLAMA_MODEL) \
			--dev-seeds $(DEV_SEEDS) --heldout-seeds $(HELDOUT_SEEDS) \
			--hypotheses $(HYPOTHESES) --noise $(NOISE) --trials $(TRIALS) --out "$(OUT)"; \
	else \
		PYTHONPATH=. $(PYTHON) experiments/nsa64/replication_matrix.py \
			--backend ollama --models $(OLLAMA_MODEL) \
			--dev-seeds $(DEV_SEEDS) --heldout-seeds $(HELDOUT_SEEDS) \
			--hypotheses $(HYPOTHESES) --noise $(NOISE) --trials $(TRIALS) --out "$(OUT)"; \
	fi

benchmark-nsa64-ollama-smoke: ## Run a small live Ollama smoke test before the full matrix
	$(MAKE) -f Makefile.nsa64 benchmark-nsa64-ollama \
		TRIALS=2 DEV_SEEDS="7" HELDOUT_SEEDS="101" HYPOTHESES="2" NOISE="0.0 0.3" \
		OUT=results/nsa64/ollama-smoke




# =========================================
# -------- Research benchmark v1 ----------
# =========================================
RESEARCH_MODELS ?= qwen2.5:3b
RESEARCH_SEEDS ?= 7 17 37
RESEARCH_DELAYS ?= 2 6 12 20
RESEARCH_TRIALS ?= 2
RESEARCH_HISTORY_LIMIT ?= 6
RESEARCH_OUT ?= results/research-v1.2

benchmark-research-v1: ## Run the falsifiable longitudinal/state benchmark against local Ollama models
	@if [ -n "$(UV)" ]; then \
		PYTHONPATH=. $(UV) run python experiments/research_v1/longitudinal_benchmark.py \
			--models $(RESEARCH_MODELS) --seeds $(RESEARCH_SEEDS) --delays $(RESEARCH_DELAYS) \
			--trials $(RESEARCH_TRIALS) --history-limit $(RESEARCH_HISTORY_LIMIT) --out "$(RESEARCH_OUT)"; \
	else \
		PYTHONPATH=. $(PYTHON) experiments/research_v1/longitudinal_benchmark.py \
			--models $(RESEARCH_MODELS) --seeds $(RESEARCH_SEEDS) --delays $(RESEARCH_DELAYS) \
			--trials $(RESEARCH_TRIALS) --history-limit $(RESEARCH_HISTORY_LIMIT) --out "$(RESEARCH_OUT)"; \
	fi


# =========================================
# -------- Research benchmark v2 ----------
# =========================================
RESEARCH_V2_MODELS ?= qwen2.5:3b
RESEARCH_V2_SEEDS ?= 7 17 37
RESEARCH_V2_DISTRACTORS ?= 10 50 100 250 500 1000
RESEARCH_V2_TRIALS ?= 2
RESEARCH_V2_HISTORY_LIMIT ?= 6
RESEARCH_V2_MEMORY_LIMIT ?= 3
RESEARCH_V2_TIMEOUT ?= 300
RESEARCH_V2_OUT ?= results/research-v2.2

benchmark-research-v2: ## Run selective persistent-memory benchmark against local Ollama models
	@if [ -n "$(UV)" ]; then \
		PYTHONPATH=. $(UV) run python experiments/research_v2/selective_memory_benchmark.py \
			--models $(RESEARCH_V2_MODELS) --seeds $(RESEARCH_V2_SEEDS) --distractors $(RESEARCH_V2_DISTRACTORS) \
			--trials $(RESEARCH_V2_TRIALS) --history-limit $(RESEARCH_V2_HISTORY_LIMIT) --memory-limit $(RESEARCH_V2_MEMORY_LIMIT) --timeout $(RESEARCH_V2_TIMEOUT) --out "$(RESEARCH_V2_OUT)"; \
	else \
		PYTHONPATH=. $(PYTHON) experiments/research_v2/selective_memory_benchmark.py \
			--models $(RESEARCH_V2_MODELS) --seeds $(RESEARCH_V2_SEEDS) --distractors $(RESEARCH_V2_DISTRACTORS) \
			--trials $(RESEARCH_V2_TRIALS) --history-limit $(RESEARCH_V2_HISTORY_LIMIT) --memory-limit $(RESEARCH_V2_MEMORY_LIMIT) --timeout $(RESEARCH_V2_TIMEOUT) --out "$(RESEARCH_V2_OUT)"; \
	fi


# =========================================
# -------- Research benchmark v3 ----------
# =========================================
RESEARCH_V3_MODELS ?= qwen2.5:3b
RESEARCH_V3_SEEDS ?= 7 17 37
RESEARCH_V3_DISTRACTORS ?= 10 50 100 250 500 1000
RESEARCH_V3_TRIALS ?= 2
RESEARCH_V3_HISTORY_LIMIT ?= 6
RESEARCH_V3_MEMORY_LIMIT ?= 3
RESEARCH_V3_TIMEOUT ?= 300
RESEARCH_V3_OUT ?= results/research-v3.1

benchmark-research-v3: ## Run temporal canonical-memory benchmark against local Ollama models
	@if [ -n "$(UV)" ]; then \
		PYTHONPATH=. $(UV) run python experiments/research_v3/temporal_memory_benchmark.py \
			--models $(RESEARCH_V3_MODELS) --seeds $(RESEARCH_V3_SEEDS) --distractors $(RESEARCH_V3_DISTRACTORS) \
			--trials $(RESEARCH_V3_TRIALS) --history-limit $(RESEARCH_V3_HISTORY_LIMIT) --memory-limit $(RESEARCH_V3_MEMORY_LIMIT) --timeout $(RESEARCH_V3_TIMEOUT) --out "$(RESEARCH_V3_OUT)"; \
	else \
		PYTHONPATH=. $(PYTHON) experiments/research_v3/temporal_memory_benchmark.py \
			--models $(RESEARCH_V3_MODELS) --seeds $(RESEARCH_V3_SEEDS) --distractors $(RESEARCH_V3_DISTRACTORS) \
			--trials $(RESEARCH_V3_TRIALS) --history-limit $(RESEARCH_V3_HISTORY_LIMIT) --memory-limit $(RESEARCH_V3_MEMORY_LIMIT) --timeout $(RESEARCH_V3_TIMEOUT) --out "$(RESEARCH_V3_OUT)"; \
	fi

# =========================================
# -------- Research benchmark v4 ----------
# =========================================
RESEARCH_V4_MODELS ?= qwen2.5:3b
RESEARCH_V4_SEEDS ?= 7 17 37
RESEARCH_V4_DISTRACTORS ?= 10 50 100 250 500 1000
RESEARCH_V4_TRIALS ?= 2
RESEARCH_V4_HISTORY_LIMIT ?= 6
RESEARCH_V4_MEMORY_LIMIT ?= 3
RESEARCH_V4_TIMEOUT ?= 300
RESEARCH_V4_OUT ?= results/research-v4.2

benchmark-research-v4: ## Run temporal semantics + retrieval attribution benchmark
	@if [ -n "$(UV)" ]; then \
		PYTHONPATH=. $(UV) run python experiments/research_v4/temporal_semantics_benchmark.py \
			--models $(RESEARCH_V4_MODELS) --seeds $(RESEARCH_V4_SEEDS) --distractors $(RESEARCH_V4_DISTRACTORS) \
			--trials $(RESEARCH_V4_TRIALS) --history-limit $(RESEARCH_V4_HISTORY_LIMIT) --memory-limit $(RESEARCH_V4_MEMORY_LIMIT) --timeout $(RESEARCH_V4_TIMEOUT) --out "$(RESEARCH_V4_OUT)"; \
	else \
		PYTHONPATH=. $(PYTHON) experiments/research_v4/temporal_semantics_benchmark.py \
			--models $(RESEARCH_V4_MODELS) --seeds $(RESEARCH_V4_SEEDS) --distractors $(RESEARCH_V4_DISTRACTORS) \
			--trials $(RESEARCH_V4_TRIALS) --history-limit $(RESEARCH_V4_HISTORY_LIMIT) --memory-limit $(RESEARCH_V4_MEMORY_LIMIT) --timeout $(RESEARCH_V4_TIMEOUT) --out "$(RESEARCH_V4_OUT)"; \
	fi



# =========================================
# -------- Neural residency ---------------
# =========================================
RESIDENCY_MODEL ?= 1.5b
RESIDENCY_MODEL_PATH ?=
RESIDENCY_RUNS ?= 3
RESIDENCY_MAX_TOKENS ?= 64
RESIDENCY_PREFETCH ?= both
RESIDENCY_PYTHON ?= $(if $(wildcard $(UV_PYTHON)),$(UV_PYTHON),$(PYTHON))
RESIDENCY_EXECUTION_MODES ?= resident,selective,disk
RESIDENCY_LOOKAHEADS ?= 1,2,4
RESIDENCY_CACHE_MODES ?= cold,warm
RESIDENCY_BUDGETS ?= 2:4,4:8
RESIDENCY_LEARNED_PREDICTOR ?= 0
RESIDENCY_ADAPTIVE_LOOKAHEAD ?= 0

residency: residency-smoke ## Run the residency smoke experiment

residency-smoke: ## Run the fast residency smoke experiment
	PYTHON="$(RESIDENCY_PYTHON)" bash scripts/run_residency_experiments.sh smoke

residency-benchmark: ## Run the local residency benchmark matrix; downloads the selected model when no path is supplied
	PYTHON="$(RESIDENCY_PYTHON)" \
	MODEL="$(RESIDENCY_MODEL)" \
	MODEL_PATH="$(RESIDENCY_MODEL_PATH)" \
	RUNS="$(RESIDENCY_RUNS)" \
	MAX_TOKENS="$(RESIDENCY_MAX_TOKENS)" \
	PREFETCH="$(RESIDENCY_PREFETCH)" \
	bash scripts/run_residency_experiments.sh benchmark "$(RESIDENCY_MODEL)" "$(RESIDENCY_MODEL_PATH)"

residency-full: ## Run the complete resident/selective/disk residency evaluation matrix
	EXECUTION_MODES="$(RESIDENCY_EXECUTION_MODES)" \
	LOOKAHEADS="$(RESIDENCY_LOOKAHEADS)" \
	CACHE_MODES="$(RESIDENCY_CACHE_MODES)" \
	BUDGETS="$(RESIDENCY_BUDGETS)" \
	LEARNED_PREDICTOR="$(RESIDENCY_LEARNED_PREDICTOR)" \
	ADAPTIVE_LOOKAHEAD="$(RESIDENCY_ADAPTIVE_LOOKAHEAD)" \
	PREFETCH="$(RESIDENCY_PREFETCH)" \
	RUNS="$(RESIDENCY_RUNS)" \
	MAX_TOKENS="$(RESIDENCY_MAX_TOKENS)" \
	PYTHON="$(RESIDENCY_PYTHON)" \
	bash scripts/run_residency_experiments.sh benchmark "$(RESIDENCY_MODEL)" "$(RESIDENCY_MODEL_PATH)"


# =========================================
# ---------------- Other ------------------
# =========================================
evidence: ## Validate the machine-readable evidence manifest
	$(PYTHON) evidence/validate_evidence.py

research: evidence benchmark ## Validate evidence and run the primary benchmark

policy-validate: ## Validate a policy: make policy-validate SAFETY_POLICY=policies/strict.yaml
	@test -n "$(SAFETY_POLICY)" || (echo "SAFETY_POLICY is required" && exit 2)
	@if [ "$(UV_EXISTS)" = "yes" ]; then PYTHONPATH=. $(UV) run python -m nsa.policy_cli validate $(SAFETY_POLICY); else PYTHONPATH=. $(PYTHON) -m nsa.policy_cli validate $(SAFETY_POLICY); fi

policy-inspect: ## Inspect a policy: make policy-inspect SAFETY_POLICY=policies/strict.yaml
	@test -n "$(SAFETY_POLICY)" || (echo "SAFETY_POLICY is required" && exit 2)
	@if [ "$(UV_EXISTS)" = "yes" ]; then PYTHONPATH=. $(UV) run python -m nsa.policy_cli inspect $(SAFETY_POLICY); else PYTHONPATH=. $(PYTHON) -m nsa.policy_cli inspect $(SAFETY_POLICY); fi


clean: ## Remove generated Python/build artifacts
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
	find . -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
	rm -rf build dist *.egg-info

# A single file that runs the server with any Python 3.10+: python dist/nsa.pyz serve
.PHONY: binary
binary:
	rm -rf build/pyz && mkdir -p build/pyz dist
	cp -r nsa build/pyz/nsa
	find build/pyz -name '__pycache__' -prune -exec rm -rf {} + && find build/pyz -name '*.pyc' -delete
	$(PYTHON) -m zipapp build/pyz -m 'nsa.api.server:main' -p '/usr/bin/env python3' -o dist/nsa.pyz
