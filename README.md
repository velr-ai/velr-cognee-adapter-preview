# Velr Cognee Adapter Preview

Preview package for the Velr hybrid adapter for Cognee. It provides:

- `GraphDBInterface` support through Velr Cypher
- `VectorDBInterface` support through Velr vector indexes
- native BM25/full-text search through `vector_engine.fulltext_search`
- optional per-dataset graph/vector database handlers that share one Velr DB file

## Status

This repository is a standalone public preview for testing the Velr Cognee
adapter before the upstream `cognee-community` package is accepted. The adapter
implementation mirrors the Velr community adapter package, while this repository
keeps preview-only packaging, tester documentation, and benchmarks.

The code in this repository is MIT licensed. See `LICENSE`.

Current preview release: `v0.1.0`. See `CHANGELOG.md` for release notes.

## Getting Started

Use Python 3.12 or 3.13. The first example runs locally and does not require
LLM or embedding API keys.

Clone the repo, create an environment, and install the preview package:

```bash
git clone https://github.com/velr-ai/velr-cognee-adapter-preview.git
cd velr-cognee-adapter-preview
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the first example:

```bash
python examples/example.py
```

Expected output:

```text
Velr node: Velr (Database)
Cognee -> Velr edge exists: True
Vector search hit: velr-doc
BM25/full-text hit: velr-doc
Shared Velr DB: .../examples/.cognee_system/databases/cognee_graph_velr.db
```

The example configures Cognee for Velr, then writes a small graph, vector
collection, and BM25/full-text index into one shared local Velr database file.

## Installation

Preview install from GitHub:

```bash
pip install "git+https://github.com/velr-ai/velr-cognee-adapter-preview.git"
```

Local editable install from this checkout:

```bash
git clone https://github.com/velr-ai/velr-cognee-adapter-preview.git
cd velr-cognee-adapter-preview
pip install -e ".[dev]"
```

Future community package install:

```bash
pip install cognee-community-hybrid-adapter-velr
```

Velr currently requires Python 3.12 or newer. This adapter requires
`velr>=0.2.42`, which includes the vector-list query and Arrow transaction
binding behavior used by Cognee's vector adapter.

## Usage

For a simple local setup, configure Cognee with Velr before calling `cognee.add`
or `cognee.cognify`:

```python
from cognee_community_hybrid_adapter_velr import configure_velr

configure_velr()
```

By default this registers the Velr providers, disables backend access control
for local development, sets Cognee's roots to `.cognee_system` and
`.cognee_data`, and points graph, vector, and full-text storage at one shared
Velr database:

```text
.cognee_system/databases/cognee_graph_velr.db
```

You can override the paths when needed:

```python
from pathlib import Path

from cognee_community_hybrid_adapter_velr import configure_velr

configure_velr(
    system_root=Path(".cognee_system"),
    data_root=Path(".cognee_data"),
    database_path=Path(".cognee_system/databases/cognee_graph_velr.db"),
)
```

Then use Cognee normally. Full Cognee ingestion also needs an LLM and embedding
provider. For the default OpenAI setup, set `LLM_API_KEY` and configure both
Cognee model layers before `add`/`cognify`:

```python
import os

import cognee
from cognee import SearchType, config

from cognee_community_hybrid_adapter_velr import configure_velr

configure_velr()

config.set_llm_provider("openai")
config.set_llm_model("openai/gpt-5-mini")
config.set_llm_api_key(os.environ["LLM_API_KEY"])

config.set_embedding_provider("openai")
config.set_embedding_model("openai/text-embedding-3-large")
config.set_embedding_dimensions(3072)
config.set_embedding_api_key(os.environ["LLM_API_KEY"])

await cognee.add(
    "Velr stores Cognee graph, vector, and BM25 search data.",
    "notes",
)
await cognee.cognify(["notes"])

chunks = await cognee.search(
    query_type=SearchType.CHUNKS_LEXICAL,
    query_text="BM25 search",
)
```

`LLM_API_KEY` may also come from your existing `OPENAI_API_KEY` environment
variable. The E2E test below uses `LLM_API_KEY` first, then falls back to
`OPENAI_API_KEY`.

If you prefer local embeddings, install Cognee's FastEmbed extra and configure
the embedding provider separately:

```bash
pip install "cognee[fastembed]"
```

```python
config.set_embedding_provider("fastembed")
config.set_embedding_model("BAAI/bge-small-en-v1.5")
config.set_embedding_dimensions(384)
```

## Configuration

The package registers these provider names:

- graph provider: `velr`
- vector provider: `velr`
- graph dataset handler: `velr`
- vector dataset handler: `velr_vector`

`configure_velr()` accepts:

- `system_root`: Cognee system directory. Defaults to `.cognee_system`.
- `data_root`: Cognee data directory. Defaults to `.cognee_data`.
- `database_path`: shared Velr database file. Defaults to
  `<system_root>/databases/cognee_graph_velr.db`.
- `enable_backend_access_control`: sets `ENABLE_BACKEND_ACCESS_CONTROL` to
  `true` or `false`. Defaults to `False`; pass `None` to leave the current
  environment unchanged.

You can also configure Cognee with environment variables:

```bash
export ENABLE_BACKEND_ACCESS_CONTROL=false
export GRAPH_DATABASE_PROVIDER=velr
export GRAPH_DATABASE_URL=/path/to/cognee_graph_velr.db
export GRAPH_DATASET_DATABASE_HANDLER=velr
export VECTOR_DB_PROVIDER=velr
export VECTOR_DB_URL=/path/to/cognee_graph_velr.db
export VECTOR_DATASET_DATABASE_HANDLER=velr_vector
```

When backend access control is enabled, Cognee creates one Velr file per dataset/user. The
graph and vector dataset handlers intentionally use the same `*.velr.db` file so graph,
vector, and full-text state stay together.

Velr may create sidecar directories next to the DB file:

- `<database>.velr-vector`
- `<database>.velr-fts`

The dataset handlers remove those sidecars during dataset deletion.

## Full-Text/BM25

Cognee discovers native lexical search dynamically by checking whether the active vector
adapter has a `fulltext_search` method. This package implements that method using Velr
full-text indexes on the same collection nodes used for vector search.

If native full-text is unavailable, Cognee falls back to its in-memory BM25 retriever.

## Development

```bash
python -m pytest tests -q
python -m ruff check .
python -m build
python -m twine check dist/*
```

Some tests require the `velr` Python package and are skipped when it is not installed.
The full Cognee ingestion test is intentionally opt-in because it calls OpenAI:

```bash
export OPENAI_API_KEY=...
COGNEE_VELR_RUN_E2E=1 python -m pytest tests/test_cognee_ingestion_e2e.py -q
```

The E2E reads the API key from `LLM_API_KEY` or `OPENAI_API_KEY`. It does not
print the key.

Run the local example after installing the package:

```bash
python examples/example.py
```

## Benchmarks

Preview-only adapter benchmarks live in `benchmarks/`.

Run a small raw graph adapter benchmark:

```bash
python benchmarks/graph_adapter_benchmark.py --nodes 1000 --fanout 3 --read-repeats 3
```

Run a larger benchmark and write JSON output:

```bash
python benchmarks/graph_adapter_benchmark.py \
  --nodes 10000 \
  --fanout 4 \
  --read-repeats 5 \
  --json-output /tmp/cognee_velr_graph_bench.json
```

See `benchmarks/README.md` for the measured operations and benchmarking notes.

## Production Notes

This repository is a preview package for external testing. Before using it in a
production service, validate these operational details in your own deployment:

- Keep the Velr DB on durable local storage. Avoid network filesystems unless
  file locking and latency have been tested under your workload.
- Back up the main `*.db` file and Velr sidecars together, including
  `*.velr-vector` and `*.velr-fts`.
- The default `configure_velr()` setting disables Cognee backend access control
  for local preview simplicity. Pass `enable_backend_access_control=None` or
  configure access control explicitly when integrating with an existing Cognee
  authorization posture.
- Validate multi-process and multi-worker concurrency for your service shape.
- Pin Python, Cognee, and Velr versions for tester reproducibility. This preview
  targets Python 3.12/3.13, `cognee>=1.1.0,<2.0.0`, and `velr>=0.2.42,<0.3`.
- Keep secrets in environment variables or your secret manager. Do not commit
  `.env` files, generated Cognee roots, logs, local DBs, or build artifacts.

## License

This preview repository is licensed under the MIT License. See `LICENSE`.
