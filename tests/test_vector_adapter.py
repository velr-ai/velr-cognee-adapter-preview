from uuid import uuid4

import pytest

pytest.importorskip("velr")

from cognee_community_hybrid_adapter_velr.vector_adapter import IndexSchema, VelrVectorAdapter


class FakeEmbeddingEngine:
    def get_vector_size(self):
        return 3

    def get_batch_size(self):
        return 100

    async def embed_text(self, texts):
        vectors = []
        for text in texts:
            normalized = str(text).lower()
            if "velr" in normalized:
                vectors.append([1.0, 0.0, 0.0])
            elif "neo" in normalized:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


@pytest.mark.asyncio
async def test_velr_vector_search_fulltext_and_retrieve(tmp_path):
    adapter = VelrVectorAdapter(
        url=str(tmp_path / f"{uuid4()}.velr.db"),
        api_key=None,
        embedding_engine=FakeEmbeddingEngine(),
    )
    collection = "DocumentChunk_text"
    velr_id = str(uuid4())
    neo_id = str(uuid4())

    await adapter.create_collection(collection, IndexSchema)
    await adapter.create_data_points(
        collection,
        [
            IndexSchema(
                id=velr_id,
                text="Velr graph vector and bm25 search",
                belongs_to_set=["DatasetA"],
            ),
            IndexSchema(
                id=neo_id,
                text="Neo4j graph traversal baseline",
                belongs_to_set=["DatasetB"],
            ),
        ],
    )

    retrieved = await adapter.retrieve(collection, [velr_id, neo_id])
    retrieved_by_id = {str(result.id): result for result in retrieved}
    assert retrieved_by_id[velr_id].payload["text"] == "Velr graph vector and bm25 search"
    assert retrieved_by_id[velr_id].payload["belongs_to_set"] == ["DatasetA"]

    vector_results = await adapter.search(
        collection,
        query_text="velr graph",
        limit=1,
        include_payload=True,
    )
    assert str(vector_results[0].id) == velr_id
    assert vector_results[0].payload["text"] == "Velr graph vector and bm25 search"

    fulltext_results = await adapter.fulltext_search(
        collection,
        "velr graph",
        limit=1,
        include_payload=True,
    )
    assert fulltext_results[0][0]["id"] == velr_id
    assert fulltext_results[0][1] > 0

    await adapter.close()


@pytest.mark.asyncio
async def test_velr_vector_remove_belongs_to_set_tags_updates_and_deletes(tmp_path):
    adapter = VelrVectorAdapter(
        url=str(tmp_path / f"{uuid4()}.velr.db"),
        api_key=None,
        embedding_engine=FakeEmbeddingEngine(),
    )
    collection = "DocumentChunk_text"
    shared_id = str(uuid4())
    only_a_id = str(uuid4())

    await adapter.create_collection(collection, IndexSchema)
    await adapter.create_data_points(
        collection,
        [
            IndexSchema(
                id=shared_id,
                text="Velr shared chunk",
                belongs_to_set=["DatasetA", "DatasetB"],
            ),
            IndexSchema(
                id=only_a_id,
                text="Velr only chunk",
                belongs_to_set=["DatasetA"],
            ),
        ],
    )

    await adapter.remove_belongs_to_set_tags(["DatasetA"])

    retrieved = await adapter.retrieve(collection, [shared_id, only_a_id])
    retrieved_by_id = {str(result.id): result for result in retrieved}
    assert retrieved_by_id[shared_id].payload["belongs_to_set"] == ["DatasetB"]
    assert only_a_id not in retrieved_by_id

    dataset_b_results = await adapter.search(
        collection,
        query_text="velr",
        limit=5,
        include_payload=True,
        node_name=["DatasetB"],
    )
    assert {str(result.id) for result in dataset_b_results} == {shared_id}

    dataset_a_results = await adapter.search(
        collection,
        query_text="velr",
        limit=5,
        include_payload=True,
        node_name=["DatasetA"],
    )
    assert dataset_a_results == []

    await adapter.close()
