import argparse
import asyncio
import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from cognee_community_hybrid_adapter_velr.graph_adapter import VelrAdapter


class Topic:
    pass


def build_nodes(node_count: int) -> list[tuple[str, dict[str, Any]]]:
    nodes = []
    topic_stride = max(10, node_count // 100)
    for index in range(node_count):
        is_topic = index % topic_stride == 0
        node_type = "Topic" if is_topic else "Entity"
        name = f"topic-{index // topic_stride}" if is_topic else f"entity-{index}"
        nodes.append(
            (
                f"node-{index}",
                {
                    "name": name,
                    "type": node_type,
                    "description": f"{node_type} {index} used for graph adapter benchmarks",
                    "source": f"document-{index % 50}",
                    "rank": index % 17,
                },
            )
        )
    return nodes


def build_edges(node_count: int, fanout: int) -> list[tuple[str, str, str, dict[str, Any]]]:
    relationship_names = [
        "mentions",
        "is_a",
        "belongs_to_set",
        "related_to",
        "cites",
    ]
    edges = []
    for source_index in range(node_count):
        for offset in range(1, fanout + 1):
            target_index = (source_index + offset) % node_count
            relationship = relationship_names[(source_index + offset) % len(relationship_names)]
            edges.append(
                (
                    f"node-{source_index}",
                    f"node-{target_index}",
                    relationship,
                    {
                        "edge_text": (
                            f"node-{source_index} {relationship} node-{target_index}"
                        ),
                        "weight": ((source_index + offset) % 100) / 100,
                    },
                )
            )
    return edges


def summarize_result(result: Any) -> str:
    if isinstance(result, tuple) and len(result) == 2:
        left, right = result
        if isinstance(left, list) and isinstance(right, list):
            return f"{len(left)} nodes, {len(right)} edges"
    if isinstance(result, list):
        return f"{len(result)} rows"
    if result is None:
        return ""
    return str(result)


async def measure(
    name: str,
    fn: Callable[[], Awaitable[Any]],
    repeat: int,
) -> dict[str, Any]:
    durations = []
    result = None
    for _ in range(repeat):
        started = time.perf_counter()
        result = await fn()
        durations.append((time.perf_counter() - started) * 1000)
    return {
        "operation": name,
        "repeat": repeat,
        "median_ms": statistics.median(durations),
        "min_ms": min(durations),
        "max_ms": max(durations),
        "shape": summarize_result(result),
    }


def print_table(results: list[dict[str, Any]]) -> None:
    columns = ["operation", "repeat", "median_ms", "min_ms", "max_ms", "shape"]
    widths = {
        column: max(
            len(column),
            *(
                len(f"{row[column]:.2f}") if column.endswith("_ms") else len(str(row[column]))
                for row in results
            ),
        )
        for column in columns
    }
    header = "  ".join(column.ljust(widths[column]) for column in columns)
    print(header)
    print("  ".join("-" * widths[column] for column in columns))
    for row in results:
        values = []
        for column in columns:
            value = row[column]
            if column.endswith("_ms"):
                value = f"{value:.2f}"
            values.append(str(value).ljust(widths[column]))
        print("  ".join(values))


async def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    db_path = Path(args.db or (Path(tempfile.gettempdir()) / "cognee_velr_graph_bench.db"))
    db_path.parent.mkdir(parents=True, exist_ok=True)

    adapter = VelrAdapter(db_path=str(db_path))
    nodes = build_nodes(args.nodes)
    edges = build_edges(args.nodes, args.fanout)
    seed_ids = [f"node-{index}" for index in range(min(args.seed_count, args.nodes))]
    node_ids = [f"node-{index}" for index in range(min(args.get_nodes_count, args.nodes))]
    edge_sample = edges[: min(args.edge_check_count, len(edges))]
    delete_ids = [
        f"node-{args.nodes - index - 1}"
        for index in range(min(args.delete_nodes_count, args.nodes))
    ]
    topic_count = max(1, args.nodes // max(10, args.nodes // 100))
    topic_names = [f"topic-{index}" for index in range(min(args.nodeset_names, topic_count))]

    results = []
    try:
        await adapter.delete_graph()
        results.append(await measure("add_nodes", lambda: adapter.add_nodes(nodes), 1))
        results.append(await measure("add_edges", lambda: adapter.add_edges(edges), 1))

        read_repeat = max(1, args.read_repeats)
        results.append(await measure("get_node", lambda: adapter.get_node("node-0"), read_repeat))
        results.append(await measure("get_nodes", lambda: adapter.get_nodes(node_ids), read_repeat))
        results.append(
            await measure("has_edges", lambda: adapter.has_edges(edge_sample), read_repeat)
        )
        results.append(
            await measure("get_graph_data", adapter.get_graph_data, read_repeat)
        )
        results.append(
            await measure(
                "get_id_filtered_graph_data",
                lambda: adapter.get_id_filtered_graph_data(seed_ids),
                read_repeat,
            )
        )
        results.append(
            await measure(
                "get_nodeset_subgraph",
                lambda: adapter.get_nodeset_subgraph(Topic, topic_names),
                read_repeat,
            )
        )
        for depth in (1, 2, 3):
            results.append(
                await measure(
                    f"get_neighborhood depth {depth}",
                    lambda depth=depth: adapter.get_neighborhood(seed_ids, depth=depth),
                    read_repeat,
                )
            )

        results.append(
            await measure("delete_nodes", lambda: adapter.delete_nodes(delete_ids), 1)
        )
        results.append(await measure("delete_graph", adapter.delete_graph, 1))
    finally:
        await adapter.close()

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark the Cognee Velr graph adapter.")
    parser.add_argument("--db", default=None, help="Velr database path.")
    parser.add_argument("--nodes", type=int, default=5000, help="Number of nodes to create.")
    parser.add_argument("--fanout", type=int, default=4, help="Outgoing edges per node.")
    parser.add_argument("--read-repeats", type=int, default=5, help="Read repetitions.")
    parser.add_argument("--seed-count", type=int, default=25, help="Seed nodes for subgraph reads.")
    parser.add_argument("--get-nodes-count", type=int, default=500, help="Node IDs for get_nodes.")
    parser.add_argument("--edge-check-count", type=int, default=1000, help="Edges for has_edges.")
    parser.add_argument(
        "--delete-nodes-count",
        type=int,
        default=100,
        help="Nodes for delete_nodes.",
    )
    parser.add_argument(
        "--nodeset-names",
        type=int,
        default=5,
        help="Topic names for NodeSet reads.",
    )
    parser.add_argument("--json-output", default=None, help="Optional JSON output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = asyncio.run(run(args))
    print_table(results)
    if args.json_output:
        output_path = Path(args.json_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nWrote {output_path}")


if __name__ == "__main__":
    main()
