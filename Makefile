PYTHON ?= /opt/homebrew/bin/python3.11
ENV_VARS = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLCONFIGDIR=/tmp/matplotlib

.PHONY: cluster report test app notebooks all

cluster:
	$(ENV_VARS) $(PYTHON) -m src.clustering

report:
	$(ENV_VARS) $(PYTHON) -m src.run_report

test:
	$(ENV_VARS) $(PYTHON) -m pytest -v

app:
	$(ENV_VARS) streamlit run app/streamlit_app.py

notebooks:
	$(ENV_VARS) $(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_physics.ipynb
	$(ENV_VARS) $(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_clustering_ablation.ipynb
	$(ENV_VARS) $(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_persona_profiling.ipynb

all: report test
