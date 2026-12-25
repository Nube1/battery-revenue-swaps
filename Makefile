# make setup      create .venv with the pinned packages
# make test       unit tests and checks on the saved results
# make outputs    rebuild tables and figures from the saved results
# make all        full rerun: simulation, robustness, tests, tables, figures
# make markets    Australian and British price test (about half a minute; needs the price files)
# make verify     compare results/ with the published numbers in reference/
# make independent  recompute the exact values without the project code (about half a minute)
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
WORKERS ?= 6


.PHONY: setup test outputs simulate markets all verify independent clean
setup:
	python3 -m venv .venv
	.venv/bin/python -m pip install -r requirements.txt
test:
	$(PY) src/test_replication.py
	$(PY) src/test_markets.py
outputs:
	$(PY) src/make_outputs.py
	$(PY) src/make_market_outputs.py
simulate:
	$(PY) src/run_experiment.py --quarters 600 --contracts 30000 --workers $(WORKERS)
	$(PY) src/supplementary.py
markets:
	@if [ -f data/prices/nem_halfhourly_rrp.csv.gz ] && [ -f data/prices/gb_halfhourly_mid.csv.gz ]; then \
		$(PY) src/run_markets.py; \
	else \
		echo "Price files not present: the observed-price test is not rerun. See data/prices/README.md."; \
	fi
all:
	$(MAKE) simulate
	$(MAKE) markets
	$(MAKE) test
	$(MAKE) outputs
	$(MAKE) verify
	$(MAKE) independent
verify:
	$(PY) scripts/verify_results.py
independent:
	$(PY) scripts/independent_check.py
clean:
	rm -rf src/*.so src/__pycache__ scripts/__pycache__ figures/*.png
