.PHONY: sim paper arxiv all clean

PDF = agent-harness-cbo.pdf
PY ?= python3
export PATH := $(HOME)/.local/bin:$(PATH)

sim:
	$(PY) experiments/simulate.py

paper: sim
	@if command -v tectonic > /dev/null 2>&1; then \
		tectonic --keep-intermediates --keep-logs paper.tex; \
	elif command -v latexmk > /dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode paper.tex; \
	else \
		echo "Neither tectonic nor latexmk found."; \
		exit 1; \
	fi
	@test -f paper.pdf && cp -f paper.pdf $(PDF)

arxiv: paper
	@mkdir -p dist/arxiv-src/generated dist/arxiv-src/figures
	@rm -f arxiv.zip dist/arxiv.zip
	@test -f paper.bbl || { echo "paper.bbl missing; arXiv needs the compiled bibliography."; exit 1; }
	@cp paper.tex paper.bbl references.bib acmart.cls ACM-Reference-Format.bst dist/arxiv-src/
	@cp generated/*.tex dist/arxiv-src/generated/
	@cp figures/*.pdf dist/arxiv-src/figures/
	@printf '%s\n' \
	  '{' \
	  '  "process": { "compiler": "pdflatex" },' \
	  '  "sources": [' \
	  '    { "filename": "paper.tex", "usage": "toplevel" }' \
	  '  ]' \
	  '}' \
	  > dist/arxiv-src/00README.json
	@printf '%s\n' \
	  'arXiv source bundle for:' \
	  '  The Agent Harness as a Cost-Based Optimizer' \
	  '' \
	  'Primary category: cs.DB. Cross-list: cs.AI, cs.LG.' \
	  'Primary file: paper.tex (pdflatex; see 00README.json)' \
	  'Bibliography: paper.bbl (required; the name must match paper.tex)' \
	  '' \
	  'Document class: acmart sigconf, nonacm. This upload is a' \
	  'preprint. It is not a conference submission.' \
	  > dist/arxiv-src/00README.txt
	@cd dist/arxiv-src && zip -9 -r ../../arxiv.zip \
	  paper.tex paper.bbl references.bib acmart.cls ACM-Reference-Format.bst \
	  generated figures 00README.json 00README.txt
	@unzip -l arxiv.zip
	@ls -lh arxiv.zip $(PDF)

all: paper arxiv

clean:
	rm -f paper.aux paper.bbl paper.blg paper.log paper.out paper.toc
	rm -f paper.fls paper.fdb_latexmk paper.synctex.gz paper.pdf
	rm -rf dist/arxiv-src
