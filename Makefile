.PHONY: install demo test clean

install:
	python3 -m pip install -r requirements.txt

# Corre el demo end-to-end (modo offline por defecto).
demo:
	python3 -m examples.run_demo

# Corre el demo con la IA real (necesita ANTHROPIC_API_KEY en el entorno).
demo-ai:
	ETLKIT_LLM=anthropic python3 -m examples.run_demo

test:
	python3 -m pytest -q

clean:
	rm -rf .etlcache *.db examples/*.db examples/.etlcache examples/receipts
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
