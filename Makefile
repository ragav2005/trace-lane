SHELL := /bin/bash
PYTHON ?= python3
PYTHON_GEO ?= python3.10

.PHONY: dirs setup-train setup-geo setup-laptop test

dirs:
	mkdir -p configs labelling training deploy evaluation tests docs data/raw data/virtual data/labels data/lockbox runs

setup-train: dirs
	$(PYTHON) -m venv .venv-train
	. .venv-train/bin/activate && \
	pip install --upgrade pip wheel setuptools && \
	pip install -r requirements-train.txt && \
	pip freeze > requirements-train.lock

setup-geo: dirs
	$(PYTHON_GEO) -m venv .venv-geo
	. .venv-geo/bin/activate && \
	pip install --upgrade pip wheel setuptools && \
	pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121 && \
	pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.3.1+cu121.html && \
	pip install -r requirements-geo.txt && \
	TORCH_CUDA_ARCH_LIST="8.9" pip install --no-build-isolation "git+https://github.com/princeton-vl/DPVO.git" && \
	pip install --no-build-isolation "git+https://github.com/cvg/GeoCalib.git" && \
	pip install --no-build-isolation "git+https://github.com/lpiccinelli-eth/UniDepth.git" && \
	pip freeze > requirements-geo.lock

setup-laptop: dirs
	$(PYTHON) -m venv .venv-laptop
	. .venv-laptop/bin/activate && \
	pip install --upgrade pip && \
	pip install torch --index-url https://download.pytorch.org/whl/cpu && \
	pip install -r requirements-laptop.txt && \
	pip freeze > requirements-laptop.lock

test:
	@if [ -d ".venv-train" ]; then VENV=".venv-train"; else VENV=".venv-laptop"; fi; \
	. $$VENV/bin/activate && pytest
