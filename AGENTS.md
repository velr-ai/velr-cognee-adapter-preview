# Adapter Preview Instructions

This repository is a standalone preview package for the Cognee Velr hybrid
adapter. It is intended for external testing before the code is proposed to
`cognee-community`.

## Scope

- Keep the package import path as `cognee_community_hybrid_adapter_velr`.
- Keep provider names stable:
  - graph provider: `velr`
  - vector provider: `velr`
  - graph dataset handler: `velr`
  - vector dataset handler: `velr_vector`
- The adapter should use Velr through the public Python driver and Cypher APIs.
  Do not add Python-side graph traversal for operations that should run in the
  database.
- Preview-only docs and benchmarks may live here. Do not assume they should be
  copied into the upstream community PR.

## Testing

Run package tests:

```bash
python -m pytest tests -q
```

Run the raw graph adapter benchmark:

```bash
python benchmarks/graph_adapter_benchmark.py --nodes 5000 --fanout 4 --read-repeats 5
```

Run formatting/linting when available:

```bash
python -m ruff check .
python -m ruff format .
```

## Release Preview

External testers can install a public GitHub preview repo with:

```bash
pip install "git+https://github.com/YOUR_ORG/cognee-velr-adapter-preview.git"
```

Use a Python version supported by Cognee and this package. Python 3.12 or 3.13
is the safest choice for tester setup.
