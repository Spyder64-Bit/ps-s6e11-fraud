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
VC    := mlp_vc mlp_vc_s1 mlp_vc_s2 mlp_vc_s3  # fixed-epoch RealMLP on value categories: can be refit

final:
	$(PY) -m fraud.run $(TREES) $(NETS) $(VC)
	$(PY) -m fraud.refit $(TREES) $(VC)

# Equal-weight rank averages. v5/v6: 13 models, fold-averaged / refit test predictions.
# v7: the same plus four RealMLP seeds on value categories (17 models); v7_full uses
# every refit there is.
blend:
	$(PY) -m fraud.blend $(TREES) $(NETS) --equal --name blend_v5
	$(PY) -m fraud.blend $(addsuffix _full,$(TREES)) $(NETS) --equal --name blend_v6
	$(PY) -m fraud.blend $(TREES) $(NETS) $(VC) --equal --name blend_v7
	$(PY) -m fraud.blend $(addsuffix _full,$(TREES)) $(NETS) $(addsuffix _full,$(VC)) --equal --name blend_v7_full
	$(PY) -m fraud.zones blend_v7_full --name blend_v8_full --zones low_merchant_risk clear_low_velocity
	$(PY) -m fraud.zones blend_v7_full --name blend_v9_full
	for b in blend_v5 blend_v6 blend_v7 blend_v7_full blend_v8_full blend_v9_full; do $(PY) -m fraud.submit $$b; done

clean:
	find . -name __pycache__ -prune -exec rm -rf {} +
