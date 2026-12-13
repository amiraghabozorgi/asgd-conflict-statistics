PYTHON ?= python
TEXFLAGS = -xelatex -interaction=nonstopmode -halt-on-error -file-line-error

.PHONY: test run figures docs reproduce

test:
	$(PYTHON) -m unittest discover -s tests -v

run:
	$(PYTHON) -m experiments.run --download

figures:
	$(PYTHON) -m experiments.render

docs:
	mkdir -p build/paper build/presentation
	cd paper && latexmk $(TEXFLAGS) -outdir=../build/paper paper.tex
	cd presentation && latexmk $(TEXFLAGS) -outdir=../build/presentation presentation.tex

reproduce:
	$(MAKE) test
	$(MAKE) run
	$(MAKE) figures
	$(MAKE) docs
