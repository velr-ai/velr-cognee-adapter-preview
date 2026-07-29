import pytest

pytest.importorskip("velr")

from cognee_community_hybrid_adapter_velr.graph_adapter import VelrAdapter


@pytest.mark.asyncio
async def test_velr_graph_roundtrip(tmp_path):
    adapter = VelrAdapter(db_path=str(tmp_path / "graph.velr.db"))

    await adapter.add_node(
        "alice",
        {
            "name": "Alice",
            "type": "Person",
            "description": "Graph database user",
        },
    )
    await adapter.add_node("bob", {"name": "Bob", "type": "Person"})
    await adapter.add_edge(
        "alice",
        "bob",
        "knows",
        {"edge_text": "Alice knows Bob", "edge_object_id": "edge-1"},
    )

    assert await adapter.is_empty() is False
    assert await adapter.has_edge("alice", "bob", "knows") is True

    alice = await adapter.get_node("alice")
    assert alice["name"] == "Alice"
    assert alice["description"] == "Graph database user"

    nodes, edges = await adapter.get_graph_data()
    assert {node_id for node_id, _ in nodes} == {"alice", "bob"}
    assert edges == [
        (
            "alice",
            "bob",
            "knows",
            {
                "edge_text": "Alice knows Bob",
                "edge_object_id": "edge-1",
                "relationship_name": "knows",
                "source_node_id": "alice",
                "target_node_id": "bob",
            },
        )
    ]

    await adapter.delete_graph()
    assert await adapter.is_empty() is True
    await adapter.close()


@pytest.mark.asyncio
async def test_velr_graph_merges_and_removes_belongs_to_set_tags(tmp_path):
    adapter = VelrAdapter(db_path=str(tmp_path / "graph-tags.velr.db"))

    await adapter.add_node(
        "shared",
        {"name": "Shared", "type": "Thing", "belongs_to_set": ["DatasetA"]},
    )
    await adapter.add_node(
        "shared",
        {"name": "Shared", "type": "Thing", "belongs_to_set": ["DatasetB"]},
    )
    await adapter.add_node(
        "only-a",
        {"name": "Only A", "type": "Thing", "belongs_to_set": ["DatasetA"]},
    )
    await adapter.add_node("set-a", {"name": "DatasetA", "type": "NodeSet"})
    await adapter.add_node("set-b", {"name": "DatasetB", "type": "NodeSet"})
    await adapter.add_edge("shared", "set-a", "belongs_to_set", {})
    await adapter.add_edge("shared", "set-b", "belongs_to_set", {})
    await adapter.add_edge("only-a", "set-a", "belongs_to_set", {})

    shared = await adapter.get_node("shared")
    assert shared["belongs_to_set"] == ["DatasetA", "DatasetB"]

    await adapter.remove_belongs_to_set_tags(["DatasetA"], node_ids=["shared"])

    shared = await adapter.get_node("shared")
    only_a = await adapter.get_node("only-a")
    assert shared["belongs_to_set"] == ["DatasetB"]
    assert only_a["belongs_to_set"] == ["DatasetA"]
    assert await adapter.has_edge("shared", "set-a", "belongs_to_set") is False
    assert await adapter.has_edge("shared", "set-b", "belongs_to_set") is True
    assert await adapter.has_edge("only-a", "set-a", "belongs_to_set") is True

    await adapter.remove_belongs_to_set_tags(["DatasetA"])

    only_a = await adapter.get_node("only-a")
    assert only_a["belongs_to_set"] == []
    assert await adapter.has_edge("only-a", "set-a", "belongs_to_set") is False
    await adapter.close()


def test_velr_graph_registered_constructor_defaults_to_local_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "cognee.base_config.get_base_config",
        lambda: type("BaseConfig", (), {"system_root_directory": str(tmp_path)})(),
    )

    db_path = VelrAdapter._resolve_db_path(None, "", "graph.velr.db")

    assert db_path == str(tmp_path / "databases" / "graph.velr.db")
