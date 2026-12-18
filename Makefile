PYTHON ?= python
export PYTHONPATH := src
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test demo demo-light readiness

test:
	$(PYTHON) -m pytest -q

demo:
	$(PYTHON) -m pytest -q tests/test_review_and_cycles.py -k 'strict_generation or strict_scale or bounded_contract'

readiness:
	$(PYTHON) -m coalpha readiness

demo-light:
	$(PYTHON) -m pytest -q -s tests/test_light.py::test_full_light_with_real_sandbox
