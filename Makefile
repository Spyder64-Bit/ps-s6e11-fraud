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

# Final models (about 30 minutes on 6 cores), then the blend
final:
	$(PY) -m fraud.run lgb_f xgb_f cat_f

blend:
	$(PY) -m fraud.blend lgb_f xgb_f cat_f --name blend_final
	$(PY) -m fraud.submit blend_final

clean:
	find . -name __pycache__ -prune -exec rm -rf {} +
