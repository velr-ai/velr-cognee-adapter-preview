import asyncio
import os
from pathlib import Path

import cognee
from cognee import SearchType, config
from cognee_community_hybrid_adapter_velr import register  # noqa: F401


async def main():
    system_root = Path(__file__).parent / ".cognee_system"
    data_root = Path(__file__).parent / ".cognee_data"
    velr_db = system_root / "databases" / "cognee_graph_velr.db"

    os.environ.setdefault("ENABLE_BACKEND_ACCESS_CONTROL", "false")

    config.system_root_directory(str(system_root))
    config.data_root_directory(str(data_root))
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

    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)

    await cognee.add(
        "Velr stores Cognee graph, vector, and BM25 full-text search data.",
        "velr_notes",
    )
    await cognee.cognify(["velr_notes"])

    results = await cognee.search(
        query_type=SearchType.CHUNKS_LEXICAL,
        query_text="BM25 full-text",
    )
    for result in results:
        print(result)


if __name__ == "__main__":
    asyncio.run(main())
