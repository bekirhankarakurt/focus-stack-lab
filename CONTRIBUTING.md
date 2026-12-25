# Contributing

1. Install the runtime libraries and the development extras: `pip install -r requirements-dev.txt`. From the repository root, set `PYTHONPATH=src` and run the package with `python -m focus_stack`.
2. Before opening a pull request run `ruff format . && ruff check . && mypy src && pytest -q`.
3. Keep tests offline, CPU-only and fast; generate small synthetic images on the fly.
4. Add a CHANGELOG entry for user-visible changes.
5. Tune fusion parameters only on seeds 100-109. Report benchmark numbers on seeds 0-9.
