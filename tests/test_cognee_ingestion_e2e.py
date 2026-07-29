import os

import pytest

os.environ.setdefault("COGNEE_LOG_FILE", "false")
os.environ.setdefault("LOG_LEVEL", "ERROR")
os.environ.setdefault("TELEMETRY_DISABLED", "1")

pytestmark = pytest.mark.asyncio


def _openai_api_key() -> str | None:
    return os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")


def _configure_openai_defaults(api_key: str) -> None:
    os.environ["LLM_API_KEY"] = api_key
    os.environ.setdefault("EMBEDDING_API_KEY", api_key)
    os.environ.setdefault("LLM_PROVIDER", "openai")
    os.environ.setdefault("LLM_MODEL", "openai/gpt-5-mini")
    os.environ.setdefault("BAML_LLM_PROVIDER", "openai")
    os.environ.setdefault("BAML_LLM_MODEL", "gpt-5-mini")
    os.environ.setdefault("EMBEDDING_PROVIDER", "openai")
    os.environ.setdefault("EMBEDDING_MODEL", "openai/text-embedding-3-small")
    os.environ.setdefault("EMBEDDING_DIMENSIONS", "1536")
    os.environ.setdefault("ENABLE_BACKEND_ACCESS_CONTROL", "false")


def _clear_cached_cognee_config() -> None:
    from cognee.infrastructure.databases.graph.config import get_graph_config
    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine
    from cognee.infrastructure.databases.relational.config import get_relational_config
    from cognee.infrastructure.databases.relational.create_relational_engine import (
        create_relational_engine,
    )
    from cognee.infrastructure.databases.vector.config import get_vectordb_config
    from cognee.infrastructure.databases.vector.create_vector_engine import _create_vector_engine
    from cognee.infrastructure.databases.vector.embeddings.config import get_embedding_config
    from cognee.infrastructure.databases.vector.embeddings.get_embedding_engine import (
        create_embedding_engine,
    )
    from cognee.infrastructure.llm.config import get_llm_config

    get_llm_config.cache_clear()
    get_embedding_config.cache_clear()
    get_vectordb_config.cache_clear()
    get_relational_config.cache_clear()
    create_embedding_engine.cache_clear()
    create_relational_engine.cache_clear()
    get_graph_config.cache_clear()
    _create_graph_engine.cache_clear()
    _create_vector_engine.cache_clear()


@pytest.mark.skipif(
    os.environ.get("COGNEE_VELR_RUN_E2E") != "1",
    reason="set COGNEE_VELR_RUN_E2E=1 to run the OpenAI-backed Cognee E2E",
)
async def test_cognee_add_cognify_search_uses_velr_full_stack(tmp_path):
    api_key = _openai_api_key()
    if not api_key:
        pytest.skip("LLM_API_KEY or OPENAI_API_KEY is required for the Cognee E2E")

    _configure_openai_defaults(api_key)

    import cognee
    from cognee import SearchType, config
    from cognee.infrastructure.databases.graph import get_graph_engine
    from cognee.infrastructure.databases.vector import get_vector_engine_async
    from cognee.infrastructure.databases.vector.config import get_vectordb_config

    from cognee_community_hybrid_adapter_velr import configure_velr

    _clear_cached_cognee_config()
    configure_velr(
        system_root=tmp_path / ".cognee_system",
        data_root=tmp_path / ".cognee_data",
    )
    config.set_llm_provider("openai")
    config.set_llm_model(os.environ["LLM_MODEL"])
    config.set_llm_api_key(api_key)
    config.set_embedding_provider("openai")
    config.set_embedding_model(os.environ["EMBEDDING_MODEL"])
    config.set_embedding_dimensions(int(os.environ["EMBEDDING_DIMENSIONS"]))
    config.set_embedding_api_key(os.environ["EMBEDDING_API_KEY"])

    dataset_name = "velr_preview_e2e"
    text = (
        "Velr is an embedded hybrid database for Cognee. "
        "It stores Cognee knowledge graph edges, vector embeddings, and BM25 full-text "
        "indexes together in one local database."
    )

    try:
        await cognee.prune.prune_data()
        await cognee.prune.prune_system(metadata=True)

        await cognee.add(text, dataset_name)
        graph_engine = await get_graph_engine()
        assert await graph_engine.is_empty()

        await cognee.cognify([dataset_name])
        assert not await graph_engine.is_empty()

        vector_engine = await get_vector_engine_async()
        vector_provider = get_vectordb_config().vector_db_provider
        assert vector_provider == "velr"
        assert "velr" in vector_engine.__class__.__name__.lower()

        chunk_results = await cognee.search(
            query_type=SearchType.CHUNKS,
            query_text="embedded hybrid database",
        )
        assert chunk_results

        lexical_results = await cognee.search(
            query_type=SearchType.CHUNKS_LEXICAL,
            query_text="BM25 full-text indexes",
        )
        assert lexical_results
    finally:
        await cognee.prune.prune_data()
        await cognee.prune.prune_system(metadata=True)
        _clear_cached_cognee_config()
