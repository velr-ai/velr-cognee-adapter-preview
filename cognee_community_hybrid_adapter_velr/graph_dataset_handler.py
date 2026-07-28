import os
from typing import Optional
from uuid import UUID

from cognee.base_config import get_base_config
from cognee.infrastructure.databases.dataset_database_handler import DatasetDatabaseHandlerInterface
from cognee.infrastructure.databases.graph.get_graph_engine import (
    aevict_graph_engines_for_database,
)
from cognee.infrastructure.files.storage.get_file_storage import get_file_storage
from cognee.modules.users.models import DatasetDatabase, User


class VelrDatasetDatabaseHandler(DatasetDatabaseHandlerInterface):
    """Dataset database handler for file-backed Velr graph databases."""

    @classmethod
    async def create_dataset(cls, dataset_id: Optional[UUID], user: Optional[User]) -> dict:
        from cognee.infrastructure.databases.graph.config import get_graph_config

        graph_config = get_graph_config()

        if graph_config.graph_database_provider != "velr":
            raise ValueError(
                "VelrDatasetDatabaseHandler can only be used with Velr graph database provider."
            )

        base_config = get_base_config()
        databases_directory_path = os.path.join(
            base_config.system_root_directory,
            "databases",
            str(user.id),
        )
        await get_file_storage(databases_directory_path).ensure_directory_exists()

        graph_db_name = f"{dataset_id}.velr.db"

        return {
            "graph_database_name": graph_db_name,
            "graph_database_url": os.path.join(databases_directory_path, graph_db_name),
            "graph_database_provider": graph_config.graph_database_provider,
            "graph_database_key": graph_config.graph_database_key,
            "graph_dataset_database_handler": graph_config.graph_dataset_database_handler,
            "graph_database_connection_info": {},
        }

    @classmethod
    async def delete_dataset(cls, dataset_database: DatasetDatabase) -> None:
        base_config = get_base_config()
        databases_directory_path = os.path.join(
            base_config.system_root_directory, "databases", str(dataset_database.owner_id)
        )
        graph_db_name = dataset_database.graph_database_name

        await aevict_graph_engines_for_database(graph_db_name)

        file_storage = get_file_storage(databases_directory_path)
        for filename in (
            graph_db_name,
            f"{graph_db_name}-wal",
            f"{graph_db_name}-shm",
            f"{graph_db_name}.wal",
            f"{graph_db_name}.shm",
        ):
            if await file_storage.is_file(filename):
                await file_storage.remove(filename)
        for sidecar_directory in (
            f"{graph_db_name}.velr-vector",
            f"{graph_db_name}.velr-fts",
        ):
            await file_storage.remove_all(sidecar_directory)
