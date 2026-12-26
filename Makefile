PYTHON ?= python
PROFILE ?= replay
EXPERIMENT ?= rgb
.PHONY: test reproduce figures verify-assets verify-environment

test:
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) -m unittest discover -s checks -v

reproduce:
	$(PYTHON) replay.py
	$(PYTHON) margins.py
	$(PYTHON) paired.py

figures:
	$(PYTHON) generate_figures.py

verify-assets:
	@test -n "$(PRIVATE_ROOT)" || (echo "Set PRIVATE_ROOT to the external project directory"; exit 1)
	$(PYTHON) scripts/verify_assets.py --experiment "$(EXPERIMENT)" --root "$(PRIVATE_ROOT)"

verify-environment:
	$(PYTHON) scripts/verify_environment.py "$(PROFILE)"

.PHONY: demo test-demo
demo:
	$(MAKE) -C examples/temporal_sampling demo

test-demo:
	$(MAKE) -C examples/temporal_sampling test
