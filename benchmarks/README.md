# Adapter Benchmarks

This folder contains preview-only benchmark tooling. These benchmarks are useful
for Velr optimization and tester feedback, but they are not meant to be part of
the upstream `cognee-community` PR unless maintainers ask for them.

## Raw Graph Adapter Benchmark

`graph_adapter_benchmark.py` measures the Velr graph adapter operations Cognee
uses most heavily:

- `add_nodes`
- `add_edges`
- `get_node`
- `get_nodes`
- `has_edges`
- `get_graph_data`
- `get_id_filtered_graph_data`
- `get_nodeset_subgraph`
- `get_neighborhood` with depth `1`, `2`, and `3`
- `delete_nodes`
- `delete_graph`

The benchmark uses deterministic synthetic graph data with repeated relationship
types and topic nodes. It does not call OpenAI, does not run Cognee ingestion,
and does not measure LLM or embedding latency.

## Setup

From the preview repo:

```bash
cd /Users/tomas/oss/velr/cognee/adapter-preview
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

If you already have a Cognee development environment, you can also run with that
environment as long as `cognee`, `velr>=0.2.42`, and `pyarrow` are importable.

## Run

Small smoke run:

```bash
python benchmarks/graph_adapter_benchmark.py --nodes 1000 --fanout 3 --read-repeats 3
```

Larger local run:

```bash
python benchmarks/graph_adapter_benchmark.py \
  --nodes 10000 \
  --fanout 4 \
  --read-repeats 5 \
  --db /tmp/cognee_velr_graph_bench.db
```

Write JSON output for sharing with Velr maintainers:

```bash
python benchmarks/graph_adapter_benchmark.py \
  --nodes 10000 \
  --fanout 4 \
  --read-repeats 5 \
  --json-output /tmp/cognee_velr_graph_bench.json
```

## Notes

- Use a local disk path for `--db`; avoid network filesystems.
- Run each backend on the same machine, Python version, graph size, and fanout.
- The benchmark recreates the graph in the selected DB file and calls
  `delete_graph` at the end.
- For live Cognee behavior, use Cognee E2E tests separately. This benchmark is
  intentionally raw adapter work.
