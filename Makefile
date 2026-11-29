PY      := .venv/bin/python
TARGET  ?= targets/pdl1.yaml

# The venv's modal CLI, not whatever `modal` is on PATH. Every Modal
# entrypoint here imports pipeline/config.py locally before it dispatches, so
# it runs under the CLI's own interpreter: a modal installed outside this venv
# (uv tool, pipx, system pip) has no pyyaml and the dispatcher dies with
# "could not import pipeline/config.py (No module named 'yaml')" before any
# GPU is reached. `make setup` installs modal into .venv for this reason.
# Override only deliberately, e.g. make boltzgen MODAL=modal.
MODAL   ?= .venv/bin/modal

# Inputs for `make set-size-curve`: the scored records to draw the curve over
# and where to write the table/chart. Override either for another campaign,
# e.g. make set-size-curve SCORED=out/mytarget/scored/records.jsonl
SCORED    ?= out/pdl1_demo/scored/records.jsonl
CURVE_OUT ?= out/pdl1_demo/set_size_curve

.DEFAULT_GOAL := help

.PHONY: help setup validate specs demo select set-size-curve test probe \
        boltzgen boltzgen-plan boltzgen-resume boltzgen-collect \
        mosaic mosaic-plan mosaic-resume mosaic-collect score score-resume \
        bench-dispatch require-run score-memory score-memory-sweep clean

help:
	@echo "Binder design pipeline (Mosaic + BoltzGen -> Boltz-2 refold -> ipSAE)"
	@echo
	@echo "  make setup                 create .venv and install local deps"
	@echo "  make validate              check hotspots resolve against the structure,"
	@echo "                             and print the survival rate the budget assumed"
	@echo "  make specs                 emit BoltzGen design specs"
	@echo "  make demo                  synthesize rows and build a CSV (no GPU, free)"
	@echo "  make select                filter + diversify + write the deliverable CSV"
	@echo "  make set-size-curve        what each submitted-set size costs in mean score"
	@echo "                             (make set-size-curve SCORED=out/x/scored/records.jsonl)"
	@echo "  make test                  run the unit tests"
	@echo "  make probe                 check the Modal GPU driver"
	@echo "  make bench-dispatch        measure dispatch wall-clock and cost (no GPU, free)"
	@echo
	@echo "  GPU stages (cost money, dispatched explicitly):"
	@echo "  make boltzgen              run BoltzGen generation on Modal, sharded + detached"
	@echo "  make boltzgen-plan         print the shard plan without dispatching anything"
	@echo "  make mosaic                run Mosaic design + ipSAE refinement on Modal"
	@echo "  make mosaic-plan           print the shard plan without dispatching anything"
	@echo "  make score                 refold candidates with Boltz-2 + ipSAE, detached"
	@echo "  make score-memory          peak GPU memory for THIS target (crop or not?)"
	@echo "  make score-memory-sweep    the same across the target size range"
	@echo
	@echo "  BoltzGen/Mosaic dispatch is DETACHED: a dropped local connection no"
	@echo "  longer kills the GPUs. Each run prints a run id; use it to re-run only"
	@echo "  what did not finish, or to fetch a finished run's designs later:"
	@echo "  make boltzgen-resume RUN=<run-id>    re-run only the missing shards"
	@echo "  make boltzgen-collect RUN=<run-id>   fetch finished shards from the volume"
	@echo "  make mosaic-resume RUN=<run-id>      (same, for Mosaic; MODE=refine|generate)"
	@echo "  make mosaic-collect RUN=<run-id>"
	@echo "  Scoring is detached too, but has no run id -- each chunk's call id"
	@echo "  is saved to disk and picked up again with:"
	@echo "  make score-resume          fetch pending scoring chunks' results"
	@echo "  To watch a still-running detached job after a local disconnect,"
	@echo "  each dispatch prints its app id/dashboard url at startup -- or list"
	@echo "  recent apps and tail one with:"
	@echo "    $(MODAL) app list"
	@echo "    $(MODAL) app logs <app-id>"
	@echo
	@echo "  Override the target with:  make validate TARGET=targets/yours.yaml"

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) numpy biopython pandas pyyaml pytest modal

validate:
	$(PY) run.py validate $(TARGET)

specs:
	$(PY) run.py specs $(TARGET)

demo:
	$(PY) run.py demo $(TARGET)
	$(PY) run.py select $(TARGET)

select:
	$(PY) run.py select $(TARGET)

set-size-curve:
	$(PY) pipeline/set_size_curve.py $(SCORED) --out-dir $(CURVE_OUT)

test:
	$(PY) -m pytest tests -q

probe:
	$(MODAL) run modal/probe_gpu.py

# Does the scoring stage fit on one GPU for this target, or must the target be
# cropped to a domain? Answer it by measurement before a long scoring run, not
# after one dies. --detach for the same reason as the generators below.
score-memory: validate
	$(MODAL) run --detach modal/probe_score_memory.py --config $(TARGET)

# The same measurement across the plausible target size range, so the crop
# threshold is known before a target of unknown size arrives.
score-memory-sweep:
	$(MODAL) run --detach modal/probe_score_memory.py \
	  --sequences-json modal/memory_sweep_sequences.json \
	  --extra-binder-length 120

# --detach is not optional here. Without it the App is tied to this shell:
# a dropped connection stops it and every GPU in flight dies with the work
# already paid for. The dispatcher refuses to start attached for that reason,
# so this flag is what makes `make boltzgen` work at all.
boltzgen: validate
	$(MODAL) run --detach modal/app_boltzgen.py --config $(TARGET) $(FLAGS)

# Free: validates, builds the specs and prints the shard plan.
boltzgen-plan: validate
	$(MODAL) run modal/app_boltzgen.py --config $(TARGET) --dry-run $(FLAGS)

boltzgen-resume: require-run
	$(MODAL) run --detach modal/app_boltzgen.py --config $(TARGET) --run-id $(RUN) $(FLAGS)

boltzgen-collect: require-run
	$(MODAL) run modal/app_boltzgen.py --config $(TARGET) --run-id $(RUN) --collect-only

MODE ?= refine

mosaic: validate
	$(MODAL) run --detach modal/app_mosaic.py --config $(TARGET) --mode $(MODE) $(FLAGS)

# Free: validates and prints the shard plan.
mosaic-plan: validate
	$(MODAL) run modal/app_mosaic.py --config $(TARGET) --mode $(MODE) --dry-run $(FLAGS)

mosaic-resume: require-run
	$(MODAL) run --detach modal/app_mosaic.py --config $(TARGET) --mode $(MODE) --run-id $(RUN) $(FLAGS)

mosaic-collect: require-run
	$(MODAL) run modal/app_mosaic.py --config $(TARGET) --mode $(MODE) --run-id $(RUN) --collect-only

require-run:
	@test -n "$(RUN)" || { \
	  echo "RUN=<run-id> is required. It is printed when a run is dispatched and"; \
	  echo "stored in out/<campaign>/boltzgen/<run-id>/manifest.json (BoltzGen) or"; \
	  echo "out/mosaic/<campaign>/<mode>/manifest.json (Mosaic)."; \
	  exit 2; }

# score has no shard/run-id system (app_score.py is untouched by the
# sharded-dispatch rework) -- its own resilient_call-based per-chunk call id
# files are the only resume mechanism here.
score:
	$(MODAL) run --detach modal/app_score.py --config $(TARGET)

score-resume:
	$(MODAL) run --detach modal/app_score.py --config $(TARGET) --resume

# Before/after wall-clock and cost per design for the dispatch layer, driven
# against the real scheduler with the GPU call stubbed out. No GPU, no spend.
bench-dispatch:
	$(PY) tests/bench_dispatch.py $(FLAGS)

# out/*/scored holds committed campaign evidence in this repo, so clean only
# removes regenerable spec scratch and caches.
clean:
	rm -rf out/*/specs
	find . -name __pycache__ -prune -exec rm -rf {} +
