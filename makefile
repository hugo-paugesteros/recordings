PYTHON = venv/bin/python

dataset:
	$(PYTHON) scripts/extract_excerpts.py
	(cd data/processed && zip -r ../processed.zip *)

clean:
	rm -rf data/processed
	rm -f data/processed.zip