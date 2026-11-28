VENV := .venv
PY   := $(VENV)/bin/python
COMP := playground-series-s6e11

.PHONY: setup data test lint final blend clean

setup:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install -r requirements.txt

# Competition data + the original dataset it was synthesised from (CC0)
data:
	$(VENV)/bin/kaggle competitions download -c $(COMP) -p data/raw
	cd data/raw && unzip -o $(COMP).zip && rm $(COMP).zip
	$(VENV)/bin/kaggle datasets download -d uditjain13/credit-card-fraud-detection-2026 -p data/external/original --unzip

test:
	$(VENV)/bin/pytest -q

lint:
	$(VENV)/bin/ruff check src tests
	$(VENV)/bin/ruff format --check src tests

# Final models: the 13 members of the final blend (several hours; the neural
# networks need a CUDA GPU), then full-data refits of the 9 tree/GLM models.
TREES := glm_k glmb_k4 glmb_xgb2 glmb_cat3 lgb_k4 xgb_k2 cat_k3 lgb_f2 cat_f2
NETS  := tabm_k tabm_f2 mlp_f2_s1 mlp_f2_s2

final:
	$(PY) -m fraud.run $(TREES) $(NETS)
	$(PY) -m fraud.refit $(TREES)

# The two final submissions: equal-weight rank averages of the same 13 models,
# with fold-averaged test predictions (blend_v5) and with full-data refits (blend_v6).
blend:
	$(PY) -m fraud.blend $(TREES) $(NETS) --equal --name blend_v5
	$(PY) -m fraud.blend $(addsuffix _full,$(TREES)) $(NETS) --equal --name blend_v6
	$(PY) -m fraud.submit blend_v5
	$(PY) -m fraud.submit blend_v6

clean:
	find . -name __pycache__ -prune -exec rm -rf {} +
