.PHONY: test acceptance demo local

test:
	python -m unittest discover -s tests -v

acceptance:
	python -m box acceptance

demo:
	python -m box demo --run-id demo --time-scale 50 --minutes 2

local:
	bash scripts/run_local.sh
