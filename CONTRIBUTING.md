# Contributing to Wall-X

Thanks for your interest in contributing to Wall-X.

## Development Setup

Follow the [GPU installation guide](README.md#environment-setup) for your
model. Run tests from the checkout with pytest installed. In the WALL-OSS-1.0 environment run
`python -m pytest -q tests --ignore=tests/test_qwen25_compat.py`.
In the Wall-OSS-0.5 environment run `python -m pytest -q tests/test_export_oss05.py tests/test_qwen25_compat.py tests/test_serving_routes.py tests/test_websocket.py tests/test_ops_fallback.py tests/test_release.py`.
Set `WALLX_RELEASE_DIST` to a directory containing one wheel and one sdist
to include the package inventory check.

Install pre-commit hooks:

```bash
pip install pre-commit
pre-commit install
```

Run checks before opening a pull request:

```bash
pre-commit run --all-files
python -m pytest tests -q
```

## Pull Requests

- Keep changes focused and include reproduction steps for bug fixes.
- Update documentation when changing user-facing behavior or commands.
- Do not include private paths, credentials, internal service URLs, or large
  checkpoint artifacts.
- Use placeholder paths such as `<path/to/checkpoint>` in examples.
