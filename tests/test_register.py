def test_registers_velr_adapters():
    import cognee_community_hybrid_adapter_velr.register  # noqa: F401
    from cognee.infrastructure.databases.dataset_database_handler import (
        supported_dataset_database_handlers,
    )
    from cognee.infrastructure.databases.graph.supported_databases import (
        supported_databases as graph_databases,
    )
    from cognee.infrastructure.databases.vector.supported_databases import (
        supported_databases as vector_databases,
    )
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
