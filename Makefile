.PHONY: help install test eda train multiclass aspects all transformer app clean

PY ?= python

help:
	@echo "make install      install the package + dev deps"
	@echo "make test         run the test suite"
	@echo "make eda          regenerate EDA figures"
	@echo "make train        train/evaluate binary models"
	@echo "make multiclass   train the 5-class + ordinal models"
	@echo "make aspects      run the aspect-based analysis"
	@echo "make all          full pipeline (classical only)"
	@echo "make transformer  full pipeline + DistilBERT fine-tune"
	@echo "make app          launch the Streamlit demo"
	@echo "make clean        remove generated artifacts"

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

eda:
	$(PY) -m sentiment_analysis.cli eda

train:
	$(PY) -m sentiment_analysis.cli train

multiclass:
	$(PY) -m sentiment_analysis.cli multiclass

aspects:
	$(PY) -m sentiment_analysis.cli aspects

all:
	$(PY) -m sentiment_analysis.cli all

transformer:
	$(PY) -m sentiment_analysis.cli all --transformer

app:
	streamlit run app/streamlit_app.py

clean:
	rm -rf artifacts reports/figures/*.png reports/metrics.json reports/RESULTS.md
