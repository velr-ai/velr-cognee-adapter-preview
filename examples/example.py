import asyncio
import os
from pathlib import Path

os.environ.setdefault("LOG_LEVEL", "ERROR")
os.environ.setdefault("COGNEE_LOG_FILE", "false")

from cognee_community_hybrid_adapter_velr import (
    IndexSchema,
    VelrAdapter,
    VelrVectorAdapter,
    configure_velr,
)

VELR_DOC_ID = "11111111-1111-4111-8111-111111111111"
COGNEE_DOC_ID = "22222222-2222-4222-8222-222222222222"


class DemoEmbeddingEngine:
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
            elif "cognee" in normalized:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


async def main():
    example_root = Path(__file__).parent
    velr_config = configure_velr(
        system_root=example_root / ".cognee_system",
        data_root=example_root / ".cognee_data",
    )

    graph = VelrAdapter(db_path=str(velr_config.database_path))
    await graph.delete_graph()
    await graph.add_node(
        "velr",
        {
            "name": "Velr",
            "type": "Database",
            "description": "Embedded graph, vector, and full-text storage.",
        },
    )
    await graph.add_node(
        "cognee",
        {
            "name": "Cognee",
            "type": "Memory",
            "description": "AI memory and knowledge graph framework.",
        },
    )
    await graph.add_edge(
        "cognee",
        "velr",
        "uses",
        {"edge_text": "Cognee uses Velr as a hybrid database."},
    )

    node = await graph.get_node("velr")
    has_edge = await graph.has_edge("cognee", "velr", "uses")
    await graph.close()

    vector = VelrVectorAdapter(
        url=str(velr_config.database_path),
        api_key=None,
        embedding_engine=DemoEmbeddingEngine(),
    )
    collection = "DocumentChunk_text"
    await vector.create_collection(collection, IndexSchema)
    await vector.create_data_points(
        collection,
        [
            IndexSchema(
                id=VELR_DOC_ID,
                text="Velr stores graph, vector, and BM25 full-text data in one local file.",
                document_name="velr-doc",
                belongs_to_set=["getting-started"],
            ),
            IndexSchema(
                id=COGNEE_DOC_ID,
                text="Cognee builds AI memory from documents and connects facts in a graph.",
                document_name="cognee-doc",
                belongs_to_set=["getting-started"],
            ),
        ],
    )

    vector_hits = await vector.search(
        collection,
        query_text="velr hybrid database",
        limit=1,
        include_payload=True,
    )
    fulltext_hits = await vector.fulltext_search(
        collection,
        "BM25 full-text",
        limit=1,
        include_payload=True,
    )
    await vector.close()

    print(f"Velr node: {node['name']} ({node['type']})")
    print(f"Cognee -> Velr edge exists: {has_edge}")
    print(f"Vector search hit: {vector_hits[0].payload['document_name']}")
    print(f"BM25/full-text hit: {fulltext_hits[0][0]['document_name']}")
    print(f"Shared Velr DB: {velr_config.database_path}")


if __name__ == "__main__":
    asyncio.run(main())
