from cognee.infrastructure.databases.dataset_database_handler import use_dataset_database_handler
from cognee.infrastructure.databases.graph import use_graph_adapter
from cognee.infrastructure.databases.vector import use_vector_adapter

from .graph_adapter import VelrAdapter
from .graph_dataset_handler import VelrDatasetDatabaseHandler
from .vector_adapter import VelrVectorAdapter
from .vector_dataset_handler import VelrVectorDatasetDatabaseHandler

use_graph_adapter("velr", VelrAdapter)
use_vector_adapter("velr", VelrVectorAdapter)
use_dataset_database_handler("velr", VelrDatasetDatabaseHandler, "velr")
use_dataset_database_handler("velr_vector", VelrVectorDatasetDatabaseHandler, "velr")
