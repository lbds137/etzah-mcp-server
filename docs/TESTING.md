# Testing Guide

## Running Tests

```bash
make test        # .venv/bin/python -m pytest tests/ -v
make test-cov    # with a coverage report (terminal and htmlcov/)

# One file or one test
.venv/bin/python -m pytest tests/unit/test_etzah/test_manager.py -v
.venv/bin/python -m pytest tests/unit/test_etzah/test_manager.py -k routing -v
```

PyCharm's built-in pytest runner works too; point it at `tests/`.

## Test Structure

- `tests/unit/test_etzah/`: providers (OpenRouter, Z.ai), the model manager,
  credentials, the model registry and filters, sessions
- `tests/unit/`: one file per tool (`test_<tool>_tool.py`), plus JSON-RPC,
  `main.py`, the tool registry and which tools may be cached
- `tests/integration/`: the orchestrator with real registry and cache objects

No test calls a real model: every provider call is mocked. To check the real
thing end to end, run the server from source and drive it over stdio (see
`docs/DEVELOPMENT.md`, Debugging Tips).

## Gates

The machine-installed push-gate hook owns the push (it checks the cloud-suite
green stamp); ruff, mypy and the full suite run in the cloud suite and CI
(Python 3.12 and 3.13). A push or merge with a failing gate doesn't go out.
That gate is machine-local to this repo's maintainers: a fresh clone has
neither the hook nor the cloud suite, and public contributors are gated by CI
on their pull requests (plus pre-commit's checks at commit time once installed
by `make install-dev`).
