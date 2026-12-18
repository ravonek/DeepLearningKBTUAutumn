# Every target is one plain command; see README "Reproduce" for the order.
PY ?= .venv/bin/python

.PHONY: setup data audit ready train-all eval figures errors test demo label normalize-test data-report

setup:            ## create the virtual environment and install pinned packages
	python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt

data:             ## download sources, build pool, apply AI labels, grouped split
	$(PY) scripts/prepare_data.py --download --pool --apply --split

label:            ## open the Streamlit labeling tool
	.venv/bin/streamlit run scripts/label_tool.py

normalize-test:   ## OWNER: clean language/label spellings and label_id in data/test/test.csv (before freezing)
	$(PY) scripts/normalize_test.py

data-report:      ## counts by split/source/language/class/status + length comparison
	$(PY) scripts/data_report.py

audit:            ## leakage / duplicate / PII audit of all splits
	$(PY) scripts/audit.py

ready:            ## readiness gate: prints READY or BLOCKED
	$(PY) scripts/check_ready.py

train-all: ready  ## EXP01-EXP08 (refuses to start unless READY)
	$(PY) scripts/run_experiment.py --all

eval:             ## final evaluation on the frozen test set (once)
	$(PY) scripts/final_eval.py

figures:
	$(PY) scripts/make_figures.py

errors:
	$(PY) scripts/errors.py

test:
	$(PY) -m pytest -q

demo:
	$(PY) scripts/predict.py "Тауар уақытында келмеді"
