# Reproduce everything:  make setup && make all
# `make all` rebuilds from data/raw (downloads are cached; only missing files are fetched).
PY := .venv/bin/python
export PYTHONHASHSEED := 0
export MPLBACKEND := Agg

.PHONY: setup download build app-db analysis figures notebooks docs test app all rebuild clean

setup:            ## create virtualenv and install pinned dependencies
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

download:         ## fetch raw data into data/raw (needs FIRMS_MAP_KEY and OPENAQ_API_KEY in .env)
	$(PY) -m src.pm25.download_weather
	$(PY) -m src.pm25.download_firms
	$(PY) -m src.pm25.download_openaq

build:            ## clean raw data, load DuckDB, run sql/*.sql, write reports/cleaning_report.md
	$(PY) -m src.pm25.build_db

app-db:           ## small dashboard database -> app/data/app.duckdb (committed, used by hosted app)
	$(PY) -m src.pm25.export_app_db

analysis:         ## lag analysis, HAC model, robustness -> reports/results.json + tables
	$(PY) -m src.pm25.analysis

figures:          ## static charts -> reports/figures
	$(PY) -m src.pm25.figures

notebooks:        ## regenerate and execute notebooks so outputs match the current data
	$(PY) scripts/make_notebooks.py
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_modelling.ipynb

docs:             ## render README.md and REPORT.md from templates + results.json
	$(PY) -m src.pm25.render_docs

test:             ## unit tests
	$(PY) -m pytest -q

app:              ## launch the dashboard
	.venv/bin/streamlit run app/app.py

all: build app-db analysis figures notebooks docs test

rebuild: download all

clean:            ## remove derived outputs (keeps data/raw)
	rm -f data/processed/pm25.duckdb reports/results.json reports/cleaning_report.md
	rm -f reports/figures/*.png reports/tables/*
