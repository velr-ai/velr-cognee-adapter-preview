from types import SimpleNamespace
from uuid import uuid4

import pytest


@pytest.mark.asyncio
async def test_velr_dataset_handlers_create_shared_file(tmp_path, monkeypatch):
    from cognee_community_hybrid_adapter_velr.graph_dataset_handler import (
        VelrDatasetDatabaseHandler,
    )
    from cognee_community_hybrid_adapter_velr import graph_dataset_handler
    from cognee_community_hybrid_adapter_velr import vector_dataset_handler
    from cognee_community_hybrid_adapter_velr.vector_dataset_handler import (
        VelrVectorDatasetDatabaseHandler,
    )

    dataset_id = uuid4()
    user = SimpleNamespace(id=uuid4())
    def base_config():
        return SimpleNamespace(system_root_directory=str(tmp_path))

    monkeypatch.setattr(graph_dataset_handler, "get_base_config", base_config)
    monkeypatch.setattr(vector_dataset_handler, "get_base_config", base_config)
    monkeypatch.setattr(
        "cognee.infrastructure.databases.graph.config.get_graph_config",
        lambda: SimpleNamespace(
            graph_database_provider="velr",
            graph_database_url="",
            graph_database_key="",
            graph_dataset_database_handler="velr",
        ),
    )
    monkeypatch.setattr(
        "cognee.infrastructure.databases.vector.config.get_vectordb_config",
        lambda: SimpleNamespace(
            vector_db_provider="velr",
            vector_db_key="",
        ),
    )

    graph_info = await VelrDatasetDatabaseHandler.create_dataset(dataset_id, user)
    vector_info = await VelrVectorDatasetDatabaseHandler.create_dataset(dataset_id, user)

    assert graph_info["graph_database_name"] == f"{dataset_id}.velr.db"
    assert vector_info["vector_database_name"] == f"{dataset_id}.velr.db"
    assert graph_info["graph_database_url"] == vector_info["vector_database_url"]
    assert graph_info["graph_dataset_database_handler"] == "velr"
    assert vector_info["vector_dataset_database_handler"] == "velr_vector"


@pytest.mark.asyncio
async def test_velr_dataset_delete_removes_sidecars(tmp_path, monkeypatch):
    from cognee_community_hybrid_adapter_velr import graph_dataset_handler
    from cognee_community_hybrid_adapter_velr import vector_dataset_handler

    owner_id = uuid4()
    db_name = "dataset.velr.db"
    db_dir = tmp_path / "databases" / str(owner_id)
    db_dir.mkdir(parents=True)
    for filename in (db_name, f"{db_name}-wal", f"{db_name}.shm"):
        (db_dir / filename).write_text("x")
    for dirname in (f"{db_name}.velr-vector", f"{db_name}.velr-fts"):
        sidecar = db_dir / dirname
        sidecar.mkdir()
        (sidecar / "index").write_text("x")

    def base_config():
        return SimpleNamespace(system_root_directory=str(tmp_path))

    monkeypatch.setattr(graph_dataset_handler, "get_base_config", base_config)
    monkeypatch.setattr(vector_dataset_handler, "get_base_config", base_config)
    monkeypatch.setattr(graph_dataset_handler, "aevict_graph_engines_for_database", _async_noop)
    monkeypatch.setattr(vector_dataset_handler, "aevict_vector_engines_for_database", _async_noop)

    dataset_database = SimpleNamespace(
        owner_id=owner_id,
        graph_database_name=db_name,
        vector_database_name=db_name,
        vector_database_url=str(db_dir / db_name),
    )

    await graph_dataset_handler.VelrDatasetDatabaseHandler.delete_dataset(dataset_database)
    await vector_dataset_handler.VelrVectorDatasetDatabaseHandler.delete_dataset(dataset_database)

    assert not (db_dir / db_name).exists()
    assert not (db_dir / f"{db_name}-wal").exists()
    assert not (db_dir / f"{db_name}.shm").exists()
    assert not (db_dir / f"{db_name}.velr-vector").exists()
    assert not (db_dir / f"{db_name}.velr-fts").exists()


async def _async_noop(*_args, **_kwargs):
    return None
