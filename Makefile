PYTHON ?= python

.PHONY: setup smoke standard extended all audit data baseline contribution ablation robustness external-benchmark visuals animations dashboard notebooks report presentation test verify
setup:
	$(PYTHON) -m pip install -r requirements.txt
smoke:
	$(PYTHON) scripts/run_all.py --profile smoke --delivery outputs/smoke/delivery
standard extended:
	$(PYTHON) scripts/run_all.py --profile $@
all audit data baseline contribution ablation robustness external-benchmark visuals animations dashboard notebooks report presentation test verify:
	$(PYTHON) scripts/run_all.py --stage $@
