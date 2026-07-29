"""Velr vector and full-text adapter for Cognee."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from cognee.infrastructure.databases.exceptions import MissingQueryParameterError
from cognee.infrastructure.databases.vector.embeddings.EmbeddingEngine import EmbeddingEngine
from cognee.infrastructure.databases.vector.exceptions import CollectionNotFoundError
from cognee.infrastructure.databases.vector.models.ScoredResult import ScoredResult
from cognee.infrastructure.databases.vector.vector_db_interface import VectorDBInterface
from cognee.infrastructure.engine import DataPoint
from cognee.infrastructure.engine.utils import parse_id
from cognee.shared.logging_utils import get_logger

logger = get_logger("VelrVectorAdapter")

VECTOR_POINT_LABEL = "VectorPoint"
VECTOR_COLLECTION_LABEL = "VectorCollection"
VECTOR_NODESET_LABEL = "VectorNodeSet"
BELONGS_TO_SET_RELATIONSHIP = "belongs_to_set"
DEFAULT_EMBEDDER_NAME = "cognee"
DEFAULT_WRITE_BATCH_SIZE = 1000
DEFAULT_FILTER_CANDIDATE_MULTIPLIER = 50
DEFAULT_FILTER_MIN_CANDIDATES = 500


class IndexSchema(DataPoint):
    """Common payload shape for vector index rows."""

    text: str
    document_id: Optional[str] = None
    document_name: Optional[str] = None
    chunk_index: Optional[int] = None
    source_chunk_id: Optional[str] = None
    importance_weight: Optional[float] = 0.5
    metadata: dict = {"index_fields": ["text"]}
    belongs_to_set: List[str] = []


def _serialize_data(data: Any) -> Any:
    if isinstance(data, dict):
        return {key: _serialize_data(value) for key, value in data.items()}
    if isinstance(data, list):
        return [_serialize_data(item) for item in data]
    if isinstance(data, datetime):
        return data.isoformat()
    if isinstance(data, UUID):
        return str(data)
    return data


def _normalize_param(value: Any) -> Any:
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _normalize_param(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_normalize_param(item) for item in value]
    return value


def _normalize_params(params: Optional[dict]) -> Optional[dict]:
    if params is None:
        return None
    return {str(key): _normalize_param(value) for key, value in params.items()}


def _identifier(name: str) -> str:
    return f"`{str(name).replace('`', '``')}`"


def _collection_digest(collection_name: str) -> str:
    return hashlib.sha1(collection_name.encode("utf-8")).hexdigest()[:16]


def _collection_label(collection_name: str) -> str:
    return f"VectorPoint_{_collection_digest(collection_name)}"


def _vector_index_name(collection_name: str) -> str:
    return f"cognee_vector_{_collection_digest(collection_name)}"


def _fulltext_index_name(collection_name: str) -> str:
    return f"cognee_fulltext_{_collection_digest(collection_name)}"


def _dedupe(values: List[str]) -> List[str]:
    return list(dict.fromkeys(value for value in values if value))


def _tag_name(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        name = value.get("name") or value.get("id")
        return str(name) if name is not None else None
    name = getattr(value, "name", None) or getattr(value, "id", None)
    return str(name) if name is not None else str(value)


def _belongs_to_set_names(values: Any) -> List[str]:
    if not values:
        return []
    if not isinstance(values, list):
        values = [values]
    return _dedupe([name for item in values if (name := _tag_name(item))])


def _payload_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _parse_payload(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _parse_tag_payload(raw: Any) -> List[str]:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return _belongs_to_set_names(raw)
        return _belongs_to_set_names(parsed)
    return _belongs_to_set_names(raw)


def _rows_to_arrow_table(rows: List[Dict[str, Any]]):
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise ImportError("The Velr vector backend requires pyarrow for batch import.") from exc

    if not rows:
        return pa.table({})

    if "embedding" in rows[0]:
        return pa.table(
            {
                "id": pa.array([row["id"] for row in rows], type=pa.string()),
                "collection_name": pa.array(
                    [row["collection_name"] for row in rows],
                    type=pa.string(),
                ),
                "text": pa.array([row["text"] for row in rows], type=pa.string()),
                "payload": pa.array([row["payload"] for row in rows], type=pa.string()),
                "belongs_to_set_json": pa.array(
                    [row["belongs_to_set_json"] for row in rows],
                    type=pa.string(),
                ),
                "embedding": pa.array(
                    [row["embedding"] for row in rows],
                    type=pa.list_(pa.float64()),
                ),
            }
        )

    return pa.Table.from_pylist(rows)


class VelrVectorAdapter(VectorDBInterface):
    """VectorDBInterface implementation using Velr native vector and full-text indexes."""

    name = "Velr"

    def __init__(
        self,
        url: str,
        api_key: Optional[str],
        embedding_engine: EmbeddingEngine,
        database_name: str = "",
        write_batch_size: int = DEFAULT_WRITE_BATCH_SIZE,
    ):
        del api_key

        try:
            from velr.driver import Velr
        except ImportError as exc:
            raise ImportError(
                "The Velr vector backend requires the optional 'velr' dependency. "
                "Install it with `pip install cognee-community-hybrid-adapter-velr` "
                "on Python >= 3.12."
            ) from exc

        self.db_path = self._resolve_db_path(url, database_name)
        self.embedding_engine = embedding_engine
        self._Velr = Velr
        self._db = None
        self._lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cognee-velr-vector")
        self._closed = False
        self._embedder_registered = False
        self.write_batch_size = max(1, int(write_batch_size or DEFAULT_WRITE_BATCH_SIZE))

        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

    @staticmethod
    def _resolve_db_path(url: str, database_name: str) -> str:
        if url and database_name and os.path.isdir(url):
            return os.path.join(url, database_name)
        if url:
            return url
        if database_name:
            if os.path.isabs(database_name):
                return database_name
            from cognee.base_config import get_base_config

            return os.path.join(get_base_config().system_root_directory, "databases", database_name)

        from cognee.base_config import get_base_config

        return os.path.join(
            get_base_config().system_root_directory,
            "databases",
            "cognee_graph_velr.db",
        )

    async def close(self) -> None:
        def close_sync() -> None:
            if self._db is not None:
                self._db.close()
                self._db = None
                self._embedder_registered = False

        if self._closed:
            return None

        async with self._lock:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._executor, close_sync)
            self._closed = True

        self._executor.shutdown(wait=True)
        return None

    def _get_db(self):
        if self._closed:
            raise RuntimeError("VelrVectorAdapter is closed.")
        if self._db is None:
            self._db = self._Velr.open(self.db_path)
            if self._db.needs_migration():
                self._db.migrate()
            self._embedder_registered = False
        self._register_embedder()
        return self._db

    def _register_embedder(self) -> None:
        if self._embedder_registered or self._db is None:
            return
        self._db.register_vector_embedder(DEFAULT_EMBEDDER_NAME, self._embed_inputs)
        self._embedder_registered = True

    def _embed_inputs(self, inputs) -> List[List[float]]:
        outputs: List[Optional[List[float]]] = [None] * len(inputs)
        texts: List[str] = []
        text_positions: List[int] = []

        for index, input_value in enumerate(inputs):
            fields = getattr(input_value, "fields", []) or []
            rendered = " ".join(str(field.display or field.value or "") for field in fields).strip()
            texts.append(rendered)
            text_positions.append(index)

        if texts:
            embedded = asyncio.run(self.embedding_engine.embed_text(texts))
            for index, vector in zip(text_positions, embedded, strict=False):
                outputs[index] = [float(value) for value in vector]

        return [vector or [] for vector in outputs]

    async def _embed_rows(self, rows: List[Dict[str, Any]]) -> None:
        vectors = await self.embed_data([str(row.get("text") or "") for row in rows])
        dimensions = int(self.embedding_engine.get_vector_size())
        if len(vectors) != len(rows):
            raise ValueError(
                f"Embedding engine returned {len(vectors)} vectors for {len(rows)} data points"
            )
        for row, vector in zip(rows, vectors, strict=True):
            embedding = [float(value) for value in vector]
            if len(embedding) != dimensions:
                raise ValueError(
                    f"Embedding vector size {len(embedding)} does not match expected {dimensions}"
                )
            row["embedding"] = embedding

    async def _execute_serialized(self, fn):
        async with self._lock:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self._executor, fn)

    async def _run(self, cypher: str, params: Optional[dict] = None) -> None:
        normalized = _normalize_params(params)

        def run_sync() -> None:
            self._get_db().run(cypher, params=normalized)

        await self._execute_serialized(run_sync)

    async def _collect_records(self, query: str, params: Optional[dict] = None) -> List[dict]:
        normalized = _normalize_params(params)

        def collect_sync() -> List[dict]:
            with self._get_db().exec_one(query, params=normalized) as table:
                return table.to_records()

        return await self._execute_serialized(collect_sync)

    async def _run_bound_batches(
        self,
        rows: List[Dict[str, Any]],
        logical_prefix: str,
        statements: List[str],
    ) -> None:
        batches = [
            (f"{logical_prefix}_{index}", _rows_to_arrow_table(batch))
            for index, batch in enumerate(self._chunks(rows, self.write_batch_size))
        ]

        def run_sync() -> None:
            db = self._get_db()
            with db.begin_tx() as tx:
                for logical_name, table in batches:
                    tx.bind_arrow(logical_name, table)
                    for statement in statements:
                        tx.run(statement.format(logical_name=logical_name))
                tx.commit()

        await self._execute_serialized(run_sync)

    async def _run_bound_batch_groups(
        self,
        groups: List[tuple[List[Dict[str, Any]], str, List[str]]],
    ) -> None:
        batches = []
        for group_index, (rows, logical_prefix, statements) in enumerate(groups):
            for index, batch in enumerate(self._chunks(rows, self.write_batch_size)):
                batches.append(
                    (
                        f"{logical_prefix}_{group_index}_{index}",
                        _rows_to_arrow_table(batch),
                        statements,
                    )
                )

        def run_sync() -> None:
            db = self._get_db()
            with db.begin_tx() as tx:
                for logical_name, table, statements in batches:
                    tx.bind_arrow(logical_name, table)
                    for statement in statements:
                        tx.run(statement.format(logical_name=logical_name))
                tx.commit()

        await self._execute_serialized(run_sync)

    @staticmethod
    def _chunks(rows: List[Dict[str, Any]], size: int):
        for start in range(0, len(rows), size):
            yield rows[start : start + size]

    def _collection_info_values(self, collection_name: str) -> Dict[str, Any]:
        return {
            "name": collection_name,
            "label": _collection_label(collection_name),
            "vector_index": _vector_index_name(collection_name),
            "fulltext_index": _fulltext_index_name(collection_name),
            "dimensions": int(self.embedding_engine.get_vector_size()),
        }

    async def _get_collection_info(self, collection_name: str) -> Dict[str, Any]:
        rows = await self._collect_records(
            """
            MATCH (collection:VectorCollection)
            WHERE collection.name = $name
            RETURN collection.label AS label,
                   collection.vector_index AS vector_index,
                   collection.fulltext_index AS fulltext_index,
                   collection.dimensions AS dimensions
            """,
            {"name": collection_name},
        )
        if not rows:
            raise CollectionNotFoundError(f"Collection '{collection_name}' not found!")
        row = rows[0]
        return {
            "name": collection_name,
            "label": row["label"],
            "vector_index": row["vector_index"],
            "fulltext_index": row["fulltext_index"],
            "dimensions": row.get("dimensions") or self.embedding_engine.get_vector_size(),
        }

    async def embed_data(self, data: List[str]) -> List[List[float]]:
        return await self.embedding_engine.embed_text(data)

    async def has_collection(self, collection_name: str) -> bool:
        rows = await self._collect_records(
            """
            MATCH (collection:VectorCollection)
            WHERE collection.name = $name
            RETURN count(collection) AS count
            """,
            {"name": collection_name},
        )
        return bool(rows and rows[0].get("count", 0) > 0)

    async def create_collection(self, collection_name: str, payload_schema: Optional[Any] = None):
        del payload_schema
        if await self.has_collection(collection_name):
            return None

        info = self._collection_info_values(collection_name)

        async with self._lock:
            loop = asyncio.get_running_loop()

            def create_sync() -> None:
                db = self._get_db()
                with db.exec_one(
                    """
                    MATCH (collection:VectorCollection)
                    WHERE collection.name = $name
                    RETURN count(collection) AS count
                    """,
                    params={"name": collection_name},
                ) as table:
                    rows = table.to_records()
                if rows and rows[0].get("count", 0) > 0:
                    return
                db.run(
                    """
                    MERGE (collection:VectorCollection {name: $name})
                    SET collection.label = $label,
                        collection.vector_index = $vector_index,
                        collection.fulltext_index = $fulltext_index,
                        collection.dimensions = $dimensions
                    """,
                    params=info,
                )

            await loop.run_in_executor(self._executor, create_sync)
        return None

    async def _ensure_vector_index(self, info: Dict[str, Any]) -> None:
        label = _identifier(info["label"])
        vector_index = _identifier(info["vector_index"])
        dimensions = int(info["dimensions"])
        await self._run(
            f"""
            CREATE VECTOR INDEX {vector_index} IF NOT EXISTS
            FOR (n:{label}) ON (n.embedding)
            OPTIONS {{
                indexConfig: {{
                    `vector.dimensions`: {dimensions},
                    `vector.similarity_function`: 'cosine'
                }}
            }}
            """
        )

    async def _ensure_fulltext_index(self, info: Dict[str, Any]) -> None:
        label = _identifier(info["label"])
        fulltext_index = _identifier(info["fulltext_index"])
        await self._run(
            f"""
            CREATE FULLTEXT INDEX {fulltext_index} IF NOT EXISTS
            FOR (n:{label}) ON EACH [n.text]
            """
        )

    async def _ensure_collection_indexes(self, info: Dict[str, Any]) -> None:
        await self._ensure_vector_index(info)

    def _row_from_data_point(self, collection_name: str, data_point: DataPoint) -> Dict[str, Any]:
        if hasattr(data_point, "model_dump"):
            try:
                payload = data_point.model_dump(mode="json")
            except TypeError:
                payload = _serialize_data(data_point.model_dump())
        else:
            payload = _serialize_data(dict(data_point))
        payload = dict(payload)
        point_id = str(payload.get("id") or data_point.id)
        text = DataPoint.get_embeddable_data(data_point)
        if text is None:
            text = ""
        text = str(text)
        tags = _belongs_to_set_names(payload.get("belongs_to_set"))
        payload["id"] = point_id
        payload["text"] = text
        payload["belongs_to_set"] = tags
        payload.setdefault("type", getattr(data_point, "type", type(data_point).__name__))
        return {
            "id": point_id,
            "collection_name": collection_name,
            "text": text,
            "payload": _payload_json(payload),
            "belongs_to_set": tags,
            "belongs_to_set_json": json.dumps(tags, separators=(",", ":")),
        }

    async def _collection_has_points(self, info: Dict[str, Any]) -> bool:
        label = _identifier(info["label"])
        rows = await self._collect_records(
            f"""
            MATCH (point:{label})
            RETURN point.id AS id
            LIMIT 1
            """
        )
        return bool(rows)

    async def _existing_belongs_to_set_for_info(
        self, info: Dict[str, Any], ids: List[str]
    ) -> Dict[str, List[str]]:
        if not ids:
            return {}
        label = _identifier(info["label"])
        rows = await self._collect_records(
            f"""
            MATCH (point:{label})
            WHERE point.id IN $ids
            RETURN point.id AS id, point.belongs_to_set_json AS belongs_to_set
            """,
            {"ids": ids},
        )
        return {
            str(row["id"]): _parse_tag_payload(row.get("belongs_to_set"))
            for row in rows
            if row.get("id") is not None
        }

    async def _existing_belongs_to_set(
        self,
        collection_name: str,
        ids: List[str],
    ) -> Dict[str, List[str]]:
        info = await self._get_collection_info(collection_name)
        return await self._existing_belongs_to_set_for_info(info, ids)

    async def create_data_points(self, collection_name: str, data_points: List[DataPoint]):
        if not data_points:
            return None

        if not await self.has_collection(collection_name):
            await self.create_collection(collection_name, type(data_points[0]))

        rows_by_id: Dict[str, Dict[str, Any]] = {}
        for data_point in data_points:
            row = self._row_from_data_point(collection_name, data_point)
            existing = rows_by_id.get(row["id"])
            if existing is not None:
                row["belongs_to_set"] = _dedupe(existing["belongs_to_set"] + row["belongs_to_set"])
                payload = _parse_payload(row["payload"])
                payload["belongs_to_set"] = row["belongs_to_set"]
                row["payload"] = _payload_json(payload)
            rows_by_id[row["id"]] = row

        rows = list(rows_by_id.values())
        await self._embed_rows(rows)
        info = await self._get_collection_info(collection_name)
        if await self._collection_has_points(info):
            existing_tags = await self._existing_belongs_to_set_for_info(
                info,
                [row["id"] for row in rows],
            )
        else:
            existing_tags = {}
        if existing_tags:
            for row in rows:
                merged_tags = _dedupe(existing_tags.get(row["id"], []) + row["belongs_to_set"])
                row["belongs_to_set"] = merged_tags
                row["belongs_to_set_json"] = json.dumps(merged_tags, separators=(",", ":"))
                payload = _parse_payload(row["payload"])
                payload["belongs_to_set"] = merged_tags
                row["payload"] = _payload_json(payload)

        label = _identifier(info["label"])
        node_labels = f":{_identifier(VECTOR_POINT_LABEL)}:{label}"
        set_label = _identifier(VECTOR_NODESET_LABEL)
        relationship = _identifier(BELONGS_TO_SET_RELATIONSHIP)
        point_rows = [
            {
                "id": row["id"],
                "collection_name": row["collection_name"],
                "text": row["text"],
                "payload": row["payload"],
                "belongs_to_set_json": row["belongs_to_set_json"],
                "embedding": row["embedding"],
            }
            for row in rows
        ]
        write_clause = (
            "MERGE (point{node_labels} {{{{id: row.id}}}})"
            if existing_tags
            else "CREATE (point{node_labels})"
        )
        point_statement = f"""
                UNWIND BIND('{{logical_name}}') AS row
                {write_clause.format(node_labels=node_labels)}
                SET point.id = row.id,
                    point.collection_name = row.collection_name,
                    point.text = row.text,
                    point.payload = row.payload,
                    point.belongs_to_set_json = row.belongs_to_set_json,
                    point.embedding = row.embedding
                """
        await self._run_bound_batches(
            point_rows,
            "_cognee_vector_points",
            [point_statement],
        )
        await self._ensure_collection_indexes(info)

        cleanup_rows = [{"id": row["id"]} for row in rows if row["id"] in existing_tags]
        if cleanup_rows:
            await self._run_bound_batches(
                cleanup_rows,
                "_cognee_vector_point_cleanup",
                [
                    f"""
                    UNWIND BIND('{{logical_name}}') AS row
                    MATCH (point:{label} {{{{id: row.id}}}})-[rel:{relationship}]->(:{set_label})
                    DELETE rel
                    """,
                ],
            )

        tag_rows = [
            {"id": row["id"], "tag": tag}
            for row in rows
            for tag in row.get("belongs_to_set", [])
        ]
        if tag_rows:
            tag_relationship_write = "MERGE" if existing_tags else "CREATE"
            await self._run_bound_batches(
                tag_rows,
                "_cognee_vector_point_tags",
                [
                    f"""
                    UNWIND BIND('{{logical_name}}') AS row
                    MATCH (point:{label} {{{{id: row.id}}}})
                    MERGE (node_set:{set_label} {{{{name: row.tag}}}})
                    {tag_relationship_write} (point)-[:{relationship}]->(node_set)
                    """,
                ],
            )
        return None

    async def create_vector_index(self, index_name: str, index_property_name: str):
        await self.create_collection(f"{index_name}_{index_property_name}")

    async def index_data_points(
        self,
        index_name: str,
        index_property_name: str,
        data_points: List[DataPoint],
    ):
        await self.create_data_points(
            f"{index_name}_{index_property_name}",
            [
                IndexSchema(
                    id=data_point.id,
                    text=DataPoint.get_embeddable_data(data_point) or "",
                    document_id=getattr(data_point, "document_id", None),
                    document_name=getattr(data_point, "document_name", None),
                    chunk_index=getattr(data_point, "chunk_index", None),
                    source_chunk_id=getattr(data_point, "source_chunk_id", None),
                    importance_weight=getattr(data_point, "importance_weight", None),
                    belongs_to_set=_belongs_to_set_names(data_point.belongs_to_set),
                )
                for data_point in data_points
            ],
        )

    async def retrieve(self, collection_name: str, data_point_ids: List[str]):
        try:
            info = await self._get_collection_info(collection_name)
        except CollectionNotFoundError:
            return []
        if not data_point_ids:
            return []

        label = _identifier(info["label"])
        rows = await self._collect_records(
            f"""
            MATCH (point:{label})
            WHERE point.id IN $ids
            RETURN point.id AS id, point.payload AS payload
            """,
            {"ids": [str(data_point_id) for data_point_id in data_point_ids]},
        )
        seen_ids = set()
        results = []
        for row in rows:
            point_id = str(row["id"])
            if point_id in seen_ids:
                continue
            seen_ids.add(point_id)
            results.append(
                ScoredResult(
                    id=parse_id(point_id),
                    payload=_parse_payload(row.get("payload")),
                    score=0,
                )
            )
        return results

    async def _collection_count(self, collection_name: str) -> int:
        info = await self._get_collection_info(collection_name)
        label = _identifier(info["label"])
        rows = await self._collect_records(
            f"""
            MATCH (point:{label})
            RETURN count(point) AS count
            """
        )
        return int(rows[0].get("count", 0)) if rows else 0

    @staticmethod
    def _node_filter_clause(node_name_filter_operator: str) -> str:
        if node_name_filter_operator == "AND":
            return """
            MATCH (node)-[:belongs_to_set]->(node_set:VectorNodeSet)
            WHERE node_set.name IN $node_names
            WITH node, score, count(DISTINCT node_set.name) AS matched_count
            WHERE matched_count = $node_name_count
            """
        return """
        MATCH (node)-[:belongs_to_set]->(node_set:VectorNodeSet)
        WHERE node_set.name IN $node_names
        WITH DISTINCT node, score
        """

    async def search(
        self,
        collection_name: str,
        query_text: Optional[str] = None,
        query_vector: Optional[List[float]] = None,
        limit: Optional[int] = 15,
        with_vector: bool = False,
        include_payload: bool = False,
        node_name: Optional[List[str]] = None,
        node_name_filter_operator: str = "OR",
    ) -> List[ScoredResult]:
        del with_vector
        if query_text is None and query_vector is None:
            raise MissingQueryParameterError()

        info = await self._get_collection_info(collection_name)
        row_count = (
            await self._collection_count(collection_name) if limit is None or node_name else None
        )
        if row_count == 0:
            return []
        if limit is None:
            limit = row_count or 0
        if limit <= 0:
            return []

        if query_vector is not None:
            query_value = [float(value) for value in query_vector]
        else:
            embedded = await self.embed_data([str(query_text or "")])
            query_value = [float(value) for value in embedded[0]]

        if node_name and row_count is not None and limit < row_count:
            candidate_limit = min(
                row_count,
                max(
                    int(limit) * DEFAULT_FILTER_CANDIDATE_MULTIPLIER,
                    DEFAULT_FILTER_MIN_CANDIDATES,
                ),
            )
        else:
            candidate_limit = row_count if node_name else limit
        candidate_limit = max(int(candidate_limit or limit), int(limit))
        filter_clause = self._node_filter_clause(node_name_filter_operator) if node_name else ""
        query = f"""
        CALL db.index.vector.queryNodes($index_name, $candidate_limit, $query) YIELD node, score
        {filter_clause}
        RETURN node.id AS id, node.payload AS payload, score AS score
        ORDER BY score DESC
        LIMIT $limit
        """
        params = {
            "index_name": info["vector_index"],
            "candidate_limit": candidate_limit,
            "query": query_value,
            "limit": int(limit),
            "node_names": [str(name) for name in node_name or []],
            "node_name_count": len(node_name or []),
        }
        rows = await self._collect_records(query, params)

        return [
            ScoredResult(
                id=parse_id(str(row["id"])),
                payload=_parse_payload(row.get("payload")) if include_payload else None,
                score=max(0.0, 1.0 - float(row.get("score") or 0.0)),
            )
            for row in rows
        ]

    async def fulltext_search(
        self,
        collection_name: str,
        query_text: str,
        limit: Optional[int] = 15,
        include_payload: bool = True,
        node_name: Optional[List[str]] = None,
        node_name_filter_operator: str = "OR",
    ) -> List[tuple[dict, float]]:
        if not query_text:
            return []
        info = await self._get_collection_info(collection_name)
        if await self._collection_count(collection_name) == 0:
            return []
        await self._ensure_fulltext_index(info)
        filter_clause = self._node_filter_clause(node_name_filter_operator) if node_name else ""
        limit_clause = "LIMIT $limit" if limit is not None else ""
        query = f"""
        CALL db.index.fulltext.queryNodes($index_name, $query) YIELD node, score
        {filter_clause}
        RETURN node.payload AS payload, score AS score
        ORDER BY score DESC
        {limit_clause}
        """
        rows = await self._collect_records(
            query,
            {
                "index_name": info["fulltext_index"],
                "query": query_text,
                "limit": int(limit or 0),
                "node_names": [str(name) for name in node_name or []],
                "node_name_count": len(node_name or []),
            },
        )
        if include_payload:
            return [
                (_parse_payload(row.get("payload")), float(row.get("score") or 0.0))
                for row in rows
            ]
        return [
            (
                {"id": _parse_payload(row.get("payload")).get("id")},
                float(row.get("score") or 0.0),
            )
            for row in rows
        ]

    async def batch_search(
        self,
        collection_name: str,
        query_texts: List[str],
        limit: Optional[int] = None,
        with_vectors: bool = False,
        include_payload: bool = False,
        node_name: Optional[List[str]] = None,
    ):
        return await asyncio.gather(
            *[
                self.search(
                    collection_name=collection_name,
                    query_text=query_text,
                    limit=limit,
                    with_vector=with_vectors,
                    include_payload=include_payload,
                    node_name=node_name,
                )
                for query_text in query_texts
            ]
        )

    async def delete_data_points(self, collection_name: str, data_point_ids: List[UUID]):
        try:
            info = await self._get_collection_info(collection_name)
        except CollectionNotFoundError:
            return None
        if not data_point_ids:
            return None
        label = _identifier(info["label"])
        await self._run(
            f"""
            MATCH (point:{label})
            WHERE point.id IN $ids
            DETACH DELETE point
            """,
            {"ids": [str(data_point_id) for data_point_id in data_point_ids]},
        )
        return None

    async def remove_belongs_to_set_tags(
        self,
        tags: List[str],
        node_ids: Optional[List[str]] = None,
    ) -> None:
        if not tags:
            return None
        if node_ids is not None and not node_ids:
            return None

        collections = await self._collect_records(
            """
            MATCH (collection:VectorCollection)
            RETURN collection.name AS name, collection.label AS label
            """
        )
        tag_set = {str(tag) for tag in tags}
        id_scope = {str(node_id) for node_id in node_ids} if node_ids is not None else None

        for collection in collections:
            name = collection.get("name")
            label = collection.get("label")
            if not name or not label:
                continue
            point_label = _identifier(label)
            params: Dict[str, Any] = {}
            where_clause = ""
            if id_scope is not None:
                where_clause = "WHERE point.id IN $ids"
                params["ids"] = sorted(id_scope)
            rows = await self._collect_records(
                f"""
                MATCH (point:{point_label})
                {where_clause}
                RETURN point.id AS id,
                       point.payload AS payload,
                       point.belongs_to_set_json AS belongs_to_set
                """,
                params,
            )
            updates = []
            deletes = []
            for row in rows:
                current = _parse_tag_payload(row.get("belongs_to_set"))
                if not any(tag in tag_set for tag in current):
                    continue
                remaining = [tag for tag in current if tag not in tag_set]
                point_id = str(row["id"])
                if not remaining:
                    deletes.append(point_id)
                    continue
                payload = _parse_payload(row.get("payload"))
                payload["belongs_to_set"] = remaining
                updates.append(
                    {
                        "id": point_id,
                        "belongs_to_set": remaining,
                        "belongs_to_set_json": json.dumps(remaining, separators=(",", ":")),
                        "payload": _payload_json(payload),
                    }
                )

            if deletes:
                await self.delete_data_points(str(name), deletes)
            if updates:
                update_rows = [
                    {key: value for key, value in row.items() if key != "belongs_to_set"}
                    for row in updates
                ]
                tag_rows = [
                    {"id": row["id"], "tag": tag}
                    for row in updates
                    for tag in row.get("belongs_to_set", [])
                ]
                groups = [
                    (
                        update_rows,
                        "_cognee_vector_detag",
                        [
                            f"""
                            UNWIND BIND('{{logical_name}}') AS row
                            MATCH (point:{point_label} {{{{id: row.id}}}})
                            SET point.belongs_to_set_json = row.belongs_to_set_json,
                                point.payload = row.payload
                            """,
                            f"""
                            UNWIND BIND('{{logical_name}}') AS row
                            MATCH (point:{point_label} {{{{id: row.id}}}})
                                -[rel:belongs_to_set]->(:VectorNodeSet)
                            DELETE rel
                            """,
                        ],
                    )
                ]
                if tag_rows:
                    groups.append(
                        (
                            tag_rows,
                            "_cognee_vector_detag_tags",
                            [
                                f"""
                                UNWIND BIND('{{logical_name}}') AS row
                                MATCH (point:{point_label} {{{{id: row.id}}}})
                                MERGE (node_set:VectorNodeSet {{{{name: row.tag}}}})
                                MERGE (point)-[:belongs_to_set]->(node_set)
                                """,
                            ],
                        )
                    )
                await self._run_bound_batch_groups(groups)
        return None

    async def prune(self):
        collections = await self._collect_records(
            """
            MATCH (collection:VectorCollection)
            RETURN collection.vector_index AS vector_index,
                   collection.fulltext_index AS fulltext_index
            """
        )
        for collection in collections:
            for key in ("vector_index", "fulltext_index"):
                index_name = collection.get(key)
                if not index_name:
                    continue
                try:
                    await self._run(f"DROP INDEX {_identifier(index_name)}")
                except Exception as error:
                    logger.debug("Velr drop index skipped for %s: %s", index_name, error)

        await self._run(
            """
            MATCH (point:VectorPoint)
            DETACH DELETE point
            """
        )
        await self._run(
            """
            MATCH (collection:VectorCollection)
            DETACH DELETE collection
            """
        )
        await self._run(
            """
            MATCH (node_set:VectorNodeSet)
            DETACH DELETE node_set
            """
        )
        return None

    async def run_migrations(self):
        await self._run("MIGRATE DATABASE")
        return None
