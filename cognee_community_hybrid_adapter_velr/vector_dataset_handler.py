import os
from typing import Optional
from uuid import UUID

from cognee.base_config import get_base_config
from cognee.infrastructure.databases.dataset_database_handler import DatasetDatabaseHandlerInterface
from cognee.infrastructure.databases.vector.create_vector_engine import (
    aevict_vector_engines_for_database,
)
from cognee.infrastructure.files.storage.get_file_storage import get_file_storage
from cognee.modules.users.models import DatasetDatabase, User


class VelrVectorDatasetDatabaseHandler(DatasetDatabaseHandlerInterface):
    """Dataset database handler for file-backed Velr vector databases."""

    @classmethod
    async def create_dataset(cls, dataset_id: Optional[UUID], user: Optional[User]) -> dict:
        from cognee.infrastructure.databases.vector.config import get_vectordb_config

        vector_config = get_vectordb_config()

        if vector_config.vector_db_provider != "velr":
            raise ValueError(
                "VelrVectorDatasetDatabaseHandler can only be used with "
                "Velr vector database provider."
            )

        base_config = get_base_config()
        databases_directory_path = os.path.join(
            base_config.system_root_directory,
            "databases",
            str(user.id),
        )
        await get_file_storage(databases_directory_path).ensure_directory_exists()

        vector_db_name = f"{dataset_id}.velr.db"

        return {
            "vector_database_provider": vector_config.vector_db_provider,
            "vector_database_url": os.path.join(databases_directory_path, vector_db_name),
            "vector_database_key": vector_config.vector_db_key,
            "vector_database_name": vector_db_name,
            "vector_dataset_database_handler": "velr_vector",
        }

    @classmethod
    async def delete_dataset(cls, dataset_database: DatasetDatabase) -> None:
        await aevict_vector_engines_for_database(dataset_database.vector_database_name)

        databases_directory_path = os.path.dirname(dataset_database.vector_database_url)
        file_storage = get_file_storage(databases_directory_path)
        for filename in (
            dataset_database.vector_database_name,
            f"{dataset_database.vector_database_name}-wal",
            f"{dataset_database.vector_database_name}-shm",
            f"{dataset_database.vector_database_name}.wal",
            f"{dataset_database.vector_database_name}.shm",
        ):
            if await file_storage.is_file(filename):
                await file_storage.remove(filename)
        for sidecar_directory in (
            f"{dataset_database.vector_database_name}.velr-vector",
            f"{dataset_database.vector_database_name}.velr-fts",
        ):
            await file_storage.remove_all(sidecar_directory)
