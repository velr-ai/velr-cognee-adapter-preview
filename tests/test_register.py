import os


def test_registers_velr_adapters():
    from cognee.infrastructure.databases.dataset_database_handler import (
        supported_dataset_database_handlers,
    )
    from cognee.infrastructure.databases.graph.supported_databases import (
        supported_databases as graph_databases,
    )
    from cognee.infrastructure.databases.vector.supported_databases import (
        supported_databases as vector_databases,
    )

    import cognee_community_hybrid_adapter_velr.register  # noqa: F401
    from cognee_community_hybrid_adapter_velr.graph_adapter import VelrAdapter
    from cognee_community_hybrid_adapter_velr.graph_dataset_handler import (
        VelrDatasetDatabaseHandler,
    )
    from cognee_community_hybrid_adapter_velr.vector_adapter import VelrVectorAdapter
    from cognee_community_hybrid_adapter_velr.vector_dataset_handler import (
        VelrVectorDatasetDatabaseHandler,
    )

    assert graph_databases["velr"] is VelrAdapter
    assert vector_databases["velr"] is VelrVectorAdapter
    assert supported_dataset_database_handlers["velr"]["handler_instance"] is (
        VelrDatasetDatabaseHandler
    )
    assert supported_dataset_database_handlers["velr_vector"]["handler_instance"] is (
        VelrVectorDatasetDatabaseHandler
    )


def test_configure_velr_sets_shared_graph_vector_config(tmp_path, monkeypatch):
    from cognee import config

    from cognee_community_hybrid_adapter_velr import configure_velr

    calls = {}
    monkeypatch.delenv("ENABLE_BACKEND_ACCESS_CONTROL", raising=False)
    monkeypatch.setattr(
        config,
        "system_root_directory",
        lambda value: calls.update(system=value),
    )
    monkeypatch.setattr(
        config,
        "data_root_directory",
        lambda value: calls.update(data=value),
    )
    monkeypatch.setattr(
        config,
        "set_graph_db_config",
        lambda value: calls.update(graph=value),
    )
    monkeypatch.setattr(
        config,
        "set_vector_db_config",
        lambda value: calls.update(vector=value),
    )

    configured = configure_velr(
        system_root=tmp_path / "system",
        data_root=tmp_path / "data",
    )

    expected_db = tmp_path / "system" / "databases" / "cognee_graph_velr.db"
    assert configured.system_root == tmp_path / "system"
    assert configured.data_root == tmp_path / "data"
    assert configured.database_path == expected_db
    assert os.environ["ENABLE_BACKEND_ACCESS_CONTROL"] == "false"
    assert calls["system"] == str(tmp_path / "system")
    assert calls["data"] == str(tmp_path / "data")
    assert calls["graph"] == {
        "graph_database_provider": "velr",
        "graph_database_url": str(expected_db),
        "graph_dataset_database_handler": "velr",
    }
    assert calls["vector"] == {
        "vector_db_provider": "velr",
        "vector_db_url": str(expected_db),
        "vector_dataset_database_handler": "velr_vector",
    }


def test_configure_velr_accepts_custom_database_path_and_preserves_access_control(
    tmp_path,
    monkeypatch,
):
    from cognee import config

    from cognee_community_hybrid_adapter_velr import configure_velr

    calls = {}
    monkeypatch.setenv("ENABLE_BACKEND_ACCESS_CONTROL", "true")
    monkeypatch.setattr(
        config,
        "system_root_directory",
        lambda value: calls.update(system=value),
    )
    monkeypatch.setattr(
        config,
        "data_root_directory",
        lambda value: calls.update(data=value),
    )
    monkeypatch.setattr(
        config,
        "set_graph_db_config",
        lambda value: calls.update(graph=value),
    )
    monkeypatch.setattr(
        config,
        "set_vector_db_config",
        lambda value: calls.update(vector=value),
    )

    database_path = tmp_path / "custom.velr.db"

    configured = configure_velr(
        system_root=tmp_path / "system",
        data_root=tmp_path / "data",
        database_path=database_path,
        enable_backend_access_control=None,
    )

    assert configured.database_path == database_path
    assert os.environ["ENABLE_BACKEND_ACCESS_CONTROL"] == "true"
    assert calls["graph"]["graph_database_url"] == str(database_path)
    assert calls["vector"]["vector_db_url"] == str(database_path)
