# Run make from a virtual environment. Targets never install or download models.
PYTHON ?= python
export OPENBLAS_NUM_THREADS := 1
export TORCHINDUCTOR_COMPILE_THREADS := 1

.PHONY: downloads test-downloads help build wheel demo compile native exact proofs test test-all check verify web check-web report replay research

help:
	@echo 'Downloads:   make downloads | test-downloads'
	@echo 'Core:        make build | demo | exact | proofs | test | check | verify'
	@echo 'Packaging:   make wheel        (pip and a setuptools build environment)'
	@echo 'Compiler:    make compile | native  (see REPRODUCE.md for dependencies)'
	@echo 'Presentation: make web | check-web | report'
	@echo 'Research:    make test-all | replay | research'
	@echo 'See README.md and REPRODUCE.md for dependencies and expected results.'

build:
	$(PYTHON) scripts/build.py

wheel:
	$(PYTHON) -m pip wheel . --no-deps -w dist

demo: build
	$(PYTHON) scripts/example.py

compile: build
	$(PYTHON) scripts/example.py --backend inductor

native:
	$(PYTHON) scripts/compile_model.py --task queue
	$(PYTHON) scripts/compile_model.py --task subject

exact:
	$(PYTHON) -I proofs/exact.py

proofs: exact
	$(PYTHON) proofs/subspace.py
	$(PYTHON) proofs/verify.py
	$(PYTHON) proofs/forward.py

test:
	$(PYTHON) -m unittest discover -s tests -p test_receiver.py -v

test-all:
	$(PYTHON) -m unittest discover -s tests -v

check:
	$(PYTHON) -I scripts/checksums.py

verify: check proofs test demo

web:
	$(PYTHON) browser/build.py

check-web: web
	$(PYTHON) browser/verify.py

report:
	$(PYTHON) reports/build.py

replay:
	$(PYTHON) demo.py --events 512 --https

research:
	$(PYTHON) reproduce.py --out rerun --compile --whole

downloads:
	$(PYTHON) -m traffic_weights.guard check data/replay/base_128.safetensors --require-match
	$(PYTHON) -m progressive.guard_trials
	$(PYTHON) -m progressive.forecast

test-downloads:
	$(PYTHON) -m unittest discover -s tests -p test_artifacts.py
	$(PYTHON) -m unittest discover -s tests -p test_review.py
	$(PYTHON) -m unittest discover -s tests -p test_progressive.py
	$(PYTHON) -m unittest discover -s tests -p test_refinement.py
	$(PYTHON) -m unittest discover -s tests -p test_dependencies.py
	$(PYTHON) -m progressive.audit
	$(PYTHON) -m progressive.explorer --check
