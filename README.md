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

Import the register module before configuring Cognee:

```python
from cognee_community_hybrid_adapter_velr import register
```

For a simple local setup, point graph and vector storage at the same Velr database file:

```python
import os
from pathlib import Path

from cognee import config
from cognee_community_hybrid_adapter_velr import register

system_root = Path(".cognee_system").resolve()
velr_db = system_root / "databases" / "cognee_graph_velr.db"

os.environ["ENABLE_BACKEND_ACCESS_CONTROL"] = "false"

config.system_root_directory(str(system_root))
config.data_root_directory(str(Path(".cognee_data").resolve()))

config.set_graph_db_config(
    {
        "graph_database_provider": "velr",
        "graph_database_url": str(velr_db),
        "graph_dataset_database_handler": "velr",
    }
)
config.set_vector_db_config(
    {
        "vector_db_provider": "velr",
        "vector_db_url": str(velr_db),
        "vector_dataset_database_handler": "velr_vector",
    }
)
```

Then use Cognee normally:

```python
import cognee
from cognee import SearchType

await cognee.add("Velr stores Cognee graph, vector, and BM25 search data.", "notes")
await cognee.cognify(["notes"])

chunks = await cognee.search(
    query_type=SearchType.CHUNKS_LEXICAL,
    query_text="BM25 search",
)
```

## Configuration

The package registers these provider names:

- graph provider: `velr`
- vector provider: `velr`
- graph dataset handler: `velr`
- vector dataset handler: `velr_vector`

For simple local development with one shared Velr database:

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
```

Some tests require the `velr` Python package and are skipped when it is not installed.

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

## License

This preview repository is licensed under the MIT License. See `LICENSE`.
