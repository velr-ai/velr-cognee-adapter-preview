from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PathLike = str | Path


@dataclass(frozen=True)
class VelrCogneeConfig:
    system_root: Path
    data_root: Path
    database_path: Path


def configure_velr(
    *,
    system_root: PathLike = ".cognee_system",
    data_root: PathLike = ".cognee_data",
    database_path: PathLike | None = None,
    enable_backend_access_control: bool | None = False,
) -> VelrCogneeConfig:
    """Register Velr and configure Cognee to use one shared Velr database."""

    from cognee import config

    import cognee_community_hybrid_adapter_velr.register  # noqa: F401

    system_root_path = _resolve_path(system_root)
    data_root_path = _resolve_path(data_root)
    database_path = (
        _resolve_path(database_path)
        if database_path is not None
        else system_root_path / "databases" / "cognee_graph_velr.db"
    )

    if enable_backend_access_control is not None:
        os.environ["ENABLE_BACKEND_ACCESS_CONTROL"] = (
            "true" if enable_backend_access_control else "false"
        )

    config.system_root_directory(str(system_root_path))
    config.data_root_directory(str(data_root_path))
    config.set_graph_db_config(
        {
            "graph_database_provider": "velr",
            "graph_database_url": str(database_path),
            "graph_dataset_database_handler": "velr",
        }
    )
    config.set_vector_db_config(
        {
            "vector_db_provider": "velr",
            "vector_db_url": str(database_path),
            "vector_dataset_database_handler": "velr_vector",
        }
    )

    return VelrCogneeConfig(
        system_root=system_root_path,
        data_root=data_root_path,
        database_path=database_path,
    )


def _resolve_path(path: PathLike) -> Path:
    return Path(path).expanduser().resolve()
