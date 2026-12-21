.PHONY: setup mock simulate tokens evaluate test lint app

setup:
	python -m pip install -e .

mock:
	python -m aegis.simulate.make_mock

simulate:
	python -m aegis.simulate.cert

tokens:
	python -m aegis.tokens

evaluate:
	python -m aegis.evaluation

test:
	pytest -q

lint:
	python -m compileall aegis tests

app:
	streamlit run app/main.py

