"""Velr graph adapter for Cognee."""

from __future__ import annotations

import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple, Type, Union
from uuid import UUID

from cognee.infrastructure.databases.graph.graph_db_interface import (
    EdgeData,
    GraphDBInterface,
    Node,
    NodeData,
)
from cognee.infrastructure.engine import DataPoint
from cognee.modules.storage.utils import JSONEncoder
from cognee.shared.logging_utils import get_logger

logger = get_logger("VelrAdapter")

PROVENANCE_COLUMNS = (
    "source_ref_keys",
    "source_dataset_ids",
    "source_run_ids",
    "source_run_refs",
)
DEFAULT_WRITE_BATCH_SIZE = 1000
DEFAULT_EDGE_WRITE_BATCH_SIZE = 1000
FALLBACK_WRITE_BATCH_SIZE = 32
FALLBACK_EDGE_WRITE_BATCH_SIZE = 8
GENERIC_RELATIONSHIP_TYPE = "EDGE"
BELONGS_TO_SET_PROPERTY = "belongs_to_set"


def _normalize_param(value: Any) -> Any:
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {str(key): _normalize_param(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_normalize_param(item) for item in value]
    return value


def _normalize_params(params: Optional[dict]) -> Optional[dict]:
    if params is None:
        return None
    return {str(key): _normalize_param(value) for key, value in params.items()}


def _json_object(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def _belongs_to_set_tags(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = [value]
    return [str(item) for item in values if item is not None and str(item)]


def _merge_belongs_to_set_values(*values: Any) -> Tuple[bool, List[str]]:
    merged = []
    seen = set()
    was_present = False
    for value in values:
        if value is not None:
            was_present = True
        for tag in _belongs_to_set_tags(value):
            if tag not in seen:
                seen.add(tag)
                merged.append(tag)
    return was_present, merged


class VelrAdapter(GraphDBInterface):
    """GraphDBInterface implementation backed by the embedded Velr Python driver."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        *,
        graph_database_url: str = "",
        graph_database_username: str = "",
        graph_database_password: str = "",
        graph_database_port: str = "",
        graph_database_key: str = "",
        database_name: str = "",
        write_batch_size: int = DEFAULT_WRITE_BATCH_SIZE,
        edge_write_batch_size: int = DEFAULT_EDGE_WRITE_BATCH_SIZE,
    ):
        del (
            graph_database_username,
            graph_database_password,
            graph_database_port,
            graph_database_key,
        )
        db_path = self._resolve_db_path(db_path, graph_database_url, database_name)
        if not db_path:
            raise EnvironmentError("Missing required Velr database path.")

        try:
            from velr.driver import Velr
        except ImportError as exc:
            raise ImportError(
                "The Velr graph backend requires the optional 'velr' dependency. "
                "Install it with `pip install cognee-community-hybrid-adapter-velr` "
                "on Python >= 3.12."
            ) from exc

        self.db_path = db_path
        self._Velr = Velr
        self._db = None
        self._lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cognee-velr")
        self._closed = False
        self.write_batch_size = max(1, int(write_batch_size or DEFAULT_WRITE_BATCH_SIZE))
        self.edge_write_batch_size = max(
            1,
            int(edge_write_batch_size or DEFAULT_EDGE_WRITE_BATCH_SIZE),
        )
        self._relationship_type_names_cache: set[str] = set()
        self._relationship_type_names_loaded = False
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

    @staticmethod
    def _resolve_db_path(
        db_path: Optional[str],
        graph_database_url: str,
        database_name: str,
    ) -> str:
        if db_path:
            return db_path
        if graph_database_url and database_name and os.path.isdir(graph_database_url):
            return os.path.join(graph_database_url, database_name)
        if graph_database_url:
            return graph_database_url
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

        if self._closed:
            return None

        async with self._lock:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._executor, close_sync)
            self._closed = True

        self._executor.shutdown(wait=True)
        return None

    async def initialize(self) -> None:
        await self._run("RETURN 1 AS ok")

    def _get_db(self):
        if self._closed:
            raise RuntimeError("VelrAdapter is closed.")
        if self._db is None:
            self._db = self._Velr.open(self.db_path)
            if self._db.needs_migration():
                self._db.migrate()
        return self._db

    async def _execute_serialized(self, fn):
        async with self._lock:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self._executor, fn)

    async def _run(self, cypher: str, params: Optional[dict] = None) -> None:
        normalized = _normalize_params(params)

        def run_sync() -> None:
            self._get_db().run(cypher, params=normalized)

        await self._execute_serialized(run_sync)

    async def _run_in_tx(self, statements: List[Tuple[str, Optional[dict]]]) -> None:
        normalized = [(cypher, _normalize_params(params)) for cypher, params in statements]

        def run_sync() -> None:
            with self._get_db().begin_tx() as tx:
                for cypher, params in normalized:
                    tx.run(cypher, params=params)
                tx.commit()

        await self._execute_serialized(run_sync)

    async def _run_bound_batches(
        self,
        rows: List[Dict[str, Any]],
        logical_prefix: str,
        cypher_template: str,
        batch_size: int,
    ) -> None:
        batches = []
        for index, batch in enumerate(self._chunks(rows, batch_size)):
            batches.append((f"{logical_prefix}_{index}", batch))

        def run_sync() -> None:
            if self._db is not None:
                self._db.close()
                self._db = None

            with self._Velr.open(self.db_path) as db:
                if db.needs_migration():
                    db.migrate()
                with db.begin_tx() as tx:
                    for logical_name, batch in batches:
                        tx.bind_records(logical_name, batch)
                        tx.run(cypher_template.format(logical_name=logical_name))
                    tx.commit()

        await self._execute_serialized(run_sync)

    async def _run_bound_batch_groups(
        self,
        groups: List[Tuple[List[Dict[str, Any]], str, str, int]],
    ) -> None:
        batches = []
        for group_index, (rows, logical_prefix, cypher_template, batch_size) in enumerate(groups):
            for index, batch in enumerate(self._chunks(rows, batch_size)):
                logical_name = f"{logical_prefix}_{group_index}_{index}"
                batches.append((logical_name, batch, cypher_template))

        def run_sync() -> None:
            if self._db is not None:
                self._db.close()
                self._db = None

            with self._Velr.open(self.db_path) as db:
                if db.needs_migration():
                    db.migrate()
                with db.begin_tx() as tx:
                    for logical_name, batch, cypher_template in batches:
                        tx.bind_records(logical_name, batch)
                        tx.run(cypher_template.format(logical_name=logical_name))
                    tx.commit()

        await self._execute_serialized(run_sync)

    def _collect_rows_sync(
        self,
        query: str,
        params: Optional[dict] = None,
        *,
        columns: Tuple[int, ...] = (),
        tuple_rows: bool = False,
    ) -> List[Any]:
        normalized = _normalize_params(params)
        rows: List[Any] = []
        with self._get_db().exec(query, params=normalized) as stream:
            for table in stream.iter_tables():
                table_rows = table.to_rows(columns=columns)
                if tuple_rows:
                    rows.extend(tuple(row) for row in table_rows)
                else:
                    rows.extend(table_rows)
        return rows

    async def _collect_rows(
        self,
        query: str,
        params: Optional[dict] = None,
        *,
        columns: Tuple[int, ...] = (),
    ) -> List[Any]:
        return await self._execute_serialized(
            lambda: self._collect_rows_sync(
                query,
                params,
                columns=columns,
            )
        )

    async def query(self, query: str, params: Optional[dict] = None) -> List[Tuple[Any, ...]]:
        return await self._execute_serialized(
            lambda: self._collect_rows_sync(query, params, tuple_rows=True)
        )

    async def is_empty(self) -> bool:
        rows = await self.query("MATCH (n:Node) RETURN count(n) AS count")
        return not rows or rows[0][0] == 0

    @staticmethod
    def _node_to_row(node: Union[DataPoint, Node]) -> Dict[str, Any]:
        if isinstance(node, tuple):
            properties = {**(node[1] or {}), "id": str(node[0])}
        elif hasattr(node, "model_dump"):
            properties = node.model_dump()
        else:
            properties = vars(node)

        properties = dict(properties)
        core_properties = {
            "id": str(properties.get("id", "")),
            "name": str(properties.get("name", "")),
            "type": str(properties.get("type", "")),
        }

        for key in (*core_properties.keys(), *PROVENANCE_COLUMNS):
            properties.pop(key, None)

        now = _now_ms()
        return {
            **core_properties,
            "properties": json.dumps(properties, cls=JSONEncoder),
            "created_at": now,
            "updated_at": now,
        }

    @staticmethod
    def _edge_to_row(edge: Tuple[str, str, str, Optional[Dict[str, Any]]]) -> Dict[str, Any]:
        source_id, target_id, relationship_name, properties = edge
        edge_properties = dict(properties or {})
        edge_properties.setdefault("relationship_name", relationship_name)
        edge_properties.setdefault("source_node_id", str(source_id))
        edge_properties.setdefault("target_node_id", str(target_id))
        for key in PROVENANCE_COLUMNS:
            edge_properties.pop(key, None)

        now = _now_ms()
        return {
            "source_id": str(source_id),
            "target_id": str(target_id),
            "relationship_name": str(relationship_name),
            "properties": json.dumps(edge_properties, cls=JSONEncoder),
            "created_at": now,
            "updated_at": now,
        }

    @classmethod
    def _merge_duplicate_node_rows(cls, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        merged_by_id: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            row = dict(row)
            node_id = str(row["id"])
            properties = _json_object(row.get("properties"))
            existing = merged_by_id.get(node_id)
            if existing is not None:
                existing_properties = _json_object(existing.get("properties"))
                has_tags, tags = _merge_belongs_to_set_values(
                    existing_properties.get(BELONGS_TO_SET_PROPERTY),
                    properties.get(BELONGS_TO_SET_PROPERTY),
                )
                if has_tags:
                    properties[BELONGS_TO_SET_PROPERTY] = tags
            row["properties"] = json.dumps(properties, cls=JSONEncoder)
            merged_by_id[node_id] = row
        return list(merged_by_id.values())

    async def _merge_existing_node_belongs_to_set(
        self,
        rows: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not rows:
            return rows

        existing_rows = await self._collect_rows(
            """
            MATCH (n:Node)
            WHERE n.id IN $ids
            RETURN n.id, n.properties
            """,
            {"ids": [row["id"] for row in rows]},
            columns=(1,),
        )
        existing_properties_by_id = {
            str(row[0]): _json_object(row[1])
            for row in existing_rows
            if row and len(row) >= 2 and row[0]
        }
        if not existing_properties_by_id:
            return rows

        merged_rows = []
        for row in rows:
            row = dict(row)
            existing_properties = existing_properties_by_id.get(str(row["id"]))
            if existing_properties is None:
                merged_rows.append(row)
                continue

            properties = _json_object(row.get("properties"))
            has_tags, tags = _merge_belongs_to_set_values(
                existing_properties.get(BELONGS_TO_SET_PROPERTY),
                properties.get(BELONGS_TO_SET_PROPERTY),
            )
            if has_tags:
                properties[BELONGS_TO_SET_PROPERTY] = tags
                row["properties"] = json.dumps(properties, cls=JSONEncoder)
            merged_rows.append(row)
        return merged_rows

    @staticmethod
    def _parse_node(data: Dict[str, Any]) -> Dict[str, Any]:
        parsed = dict(data)
        props = _json_object(parsed.pop("properties", None))
        parsed.update(props)
        return parsed

    @staticmethod
    def _node_from_columns(node_id: str, name: str, node_type: str, properties: Any) -> Node:
        data = {"id": str(node_id), "name": name, "type": node_type}
        data.update(_json_object(properties))
        return str(node_id), data

    @staticmethod
    def _edge_from_columns(
        source_id: str, target_id: str, relationship_name: str, properties: Any
    ) -> EdgeData:
        data = _json_object(properties)
        return str(source_id), str(target_id), str(relationship_name), data

    @staticmethod
    def _relationship_type_name(relationship_name: str) -> str:
        relationship_name = str(relationship_name)
        if not relationship_name:
            return GENERIC_RELATIONSHIP_TYPE
        return relationship_name

    @classmethod
    def _relationship_type_pattern(cls, relationship_name: str) -> str:
        relationship_type = cls._relationship_type_name(relationship_name)
        return cls._relationship_type_identifier(relationship_type)

    @staticmethod
    def _relationship_type_identifier(relationship_type: str) -> str:
        return f"`{str(relationship_type).replace('`', '``')}`"

    @classmethod
    def _relationship_type_list(cls, edge_types: List[str]) -> str:
        relationship_types = sorted(
            {
                cls._relationship_type_name(str(edge_type))
                for edge_type in edge_types
            }
        )
        return "|".join(
            cls._relationship_type_identifier(relationship_type)
            for relationship_type in relationship_types
        )

    @classmethod
    def _fixed_relationship_pattern(
        cls,
        edge_types: Optional[List[str]],
    ) -> str:
        if not edge_types:
            return "[]"

        return f"[:{cls._relationship_type_list(edge_types)}]"

    @classmethod
    def _varlen_relationship_pattern(
        cls,
        edge_types: Optional[List[str]],
        depth: int,
    ) -> str:
        if not edge_types:
            return f"[*1..{depth}]"

        return f"[:{cls._relationship_type_list(edge_types)}*1..{depth}]"

    @classmethod
    def _group_rows_by_relationship_type(
        cls,
        rows: List[Dict[str, Any]],
    ) -> Dict[str, List[Dict[str, Any]]]:
        typed_rows: Dict[str, List[Dict[str, Any]]] = {}
        for row in rows:
            relationship_name = str(row["relationship_name"])
            relationship_type = cls._relationship_type_name(relationship_name)
            typed_rows.setdefault(relationship_type, []).append(row)
        return typed_rows

    def _record_relationship_types(self, rows: List[Dict[str, Any]]) -> None:
        for row in rows:
            relationship_type = self._relationship_type_name(row["relationship_name"])
            self._relationship_type_names_cache.add(relationship_type)

    async def _relationship_type_names_for_reads(self) -> List[str]:
        if not self._relationship_type_names_loaded:
            rows = await self.query(
                """
                MATCH ()-[r]->()
                RETURN DISTINCT type(r) AS relationship_type
                """
            )
            self._relationship_type_names_cache.update(
                str(row[0]) for row in rows if row and row[0]
            )
            self._relationship_type_names_loaded = True
        return sorted(self._relationship_type_names_cache)

    async def _relationship_type_names_for_filter(
        self,
        edge_types: Optional[List[str]],
    ) -> List[str]:
        if not edge_types:
            return await self._relationship_type_names_for_reads()

        typed_relationship_types: set[str] = set()
        for edge_type in edge_types:
            relationship_type = self._relationship_type_name(str(edge_type))
            typed_relationship_types.add(relationship_type)

        return sorted(typed_relationship_types)

    @staticmethod
    def _relationship_where_clause(conditions: List[str]) -> str:
        active_conditions = [condition for condition in conditions if condition]
        if not active_conditions:
            return ""
        return "WHERE " + " AND ".join(active_conditions)

    async def _relationship_edges_for_filter(
        self,
        endpoint_condition: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        edge_types: Optional[List[str]] = None,
    ) -> List[EdgeData]:
        if not edge_types:
            where_clause = self._relationship_where_clause(
                [endpoint_condition] if endpoint_condition else []
            )
            rows = await self._collect_rows(
                f"""
                MATCH (source:Node)-[r]->(target:Node)
                {where_clause}
                RETURN source.id, target.id,
                       type(r) AS relationship_name,
                       r.properties AS relationship_properties
                """,
                dict(params or {}),
                columns=(3,),
            )
            return [
                self._edge_from_columns(row[0], row[1], row[2], row[3])
                for row in rows
                if row and len(row) >= 4
            ]

        relationship_types = await self._relationship_type_names_for_filter(edge_types)
        edges: List[EdgeData] = []
        for relationship_type in relationship_types:
            query_params = dict(params or {})
            conditions = [endpoint_condition] if endpoint_condition else []
            where_clause = self._relationship_where_clause(conditions)
            relationship_pattern = VelrAdapter._relationship_type_identifier(
                relationship_type
            )
            rows = await self._collect_rows(
                f"""
                MATCH (source:Node)-[r:{relationship_pattern}]->(target:Node)
                {where_clause}
                RETURN source.id, target.id,
                       r.properties AS relationship_properties
                """,
                query_params,
                columns=(2,),
            )
            edges.extend(
                self._edge_from_columns(
                    row[0],
                    row[1],
                    relationship_type,
                    row[2],
                )
                for row in rows
                if row and len(row) >= 3
            )
        return edges

    async def _neighbor_ids_for_ids(
        self,
        node_ids: List[str],
        require_all_primary: bool,
    ) -> List[str]:
        matched_by_neighbor: Dict[str, set[str]] = {}
        rows = await self._collect_rows(
            """
            MATCH (n:Node)-[]-(neighbor:Node)
            WHERE n.id IN $ids
            RETURN n.id, neighbor.id
            """,
            {"ids": node_ids},
        )
        for row in rows:
            if row and len(row) >= 2 and row[1]:
                matched_by_neighbor.setdefault(str(row[1]), set()).add(str(row[0]))

        if require_all_primary:
            primary_count = len(set(node_ids))
            return sorted(
                neighbor_id
                for neighbor_id, matched_ids in matched_by_neighbor.items()
                if len(matched_ids) == primary_count
            )
        return sorted(matched_by_neighbor)

    async def _relationship_edges_with_nodes_for_filter(
        self,
        endpoint_condition: str,
        params: Dict[str, Any],
    ) -> Tuple[List[Node], List[EdgeData]]:
        nodes_by_id: Dict[str, Node] = {}
        edges: List[EdgeData] = []
        rows = await self._collect_rows(
            f"""
            MATCH (source:Node)-[r]->(target:Node)
            WHERE {endpoint_condition}
            RETURN source.id, source.name, source.type, source.properties,
                   target.id, target.name, target.type, target.properties,
                   type(r) AS relationship_name,
                   r.properties AS relationship_properties
            """,
            params,
            columns=(3, 7, 9),
        )
        for row in rows:
            if not row or len(row) < 10:
                continue
            source = self._node_from_columns(row[0], row[1], row[2], row[3])
            target = self._node_from_columns(row[4], row[5], row[6], row[7])
            nodes_by_id[source[0]] = source
            nodes_by_id[target[0]] = target
            edges.append(
                self._edge_from_columns(
                    row[0],
                    row[4],
                    row[8],
                    row[9],
                )
            )
        return list(nodes_by_id.values()), edges

    def _chunks(
        self, items: List[Dict[str, Any]], batch_size: Optional[int] = None
    ) -> List[List[Dict[str, Any]]]:
        size = max(1, int(batch_size or self.write_batch_size))
        return [
            items[index : index + size]
            for index in range(0, len(items), size)
        ]

    @staticmethod
    def _node_batch_statement(rows: List[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
        merge_clauses = []
        set_clauses = []
        params: Dict[str, Any] = {}

        for index, row in enumerate(rows):
            var = f"n{index}"
            suffix = str(index)
            merge_clauses.append(f"MERGE ({var}:Node {{id: $id{suffix}}})")
            set_clauses.extend(
                [
                    f"{var}.name = $name{suffix}",
                    f"{var}.type = $type{suffix}",
                    f"{var}.properties = $properties{suffix}",
                    f"{var}.created_at = coalesce({var}.created_at, $created_at{suffix})",
                    f"{var}.updated_at = $updated_at{suffix}",
                ]
            )
            for key, value in row.items():
                params[f"{key}{suffix}"] = value

        cypher = " ".join(merge_clauses)
        cypher += " SET " + ", ".join(set_clauses)
        cypher += " RETURN count(n0) AS count"
        return cypher, params

    @staticmethod
    def _edge_batch_statement(
        rows: List[Dict[str, Any]],
        relationship_type: str,
    ) -> Tuple[str, Dict[str, Any]]:
        match_terms = []
        merge_clauses = []
        set_clauses = []
        params: Dict[str, Any] = {}

        for index, row in enumerate(rows):
            source_var = f"source{index}"
            target_var = f"target{index}"
            rel_var = f"r{index}"
            suffix = str(index)
            match_terms.append(f"({source_var}:Node {{id: $source_id{suffix}}})")
            match_terms.append(f"({target_var}:Node {{id: $target_id{suffix}}})")
            relationship_pattern = VelrAdapter._relationship_type_identifier(
                relationship_type
            )
            merge_clauses.append(
                f"MERGE ({source_var})-[{rel_var}:{relationship_pattern}]->({target_var})"
            )
            set_clauses.extend(
                [
                    f"{rel_var}.properties = $properties{suffix}",
                    f"{rel_var}.created_at = coalesce({rel_var}.created_at, $created_at{suffix})",
                    f"{rel_var}.updated_at = $updated_at{suffix}",
                ]
            )
            for key, value in row.items():
                params[f"{key}{suffix}"] = value

        cypher = "MATCH " + ", ".join(match_terms)
        cypher += " " + " ".join(merge_clauses)
        cypher += " SET " + ", ".join(set_clauses)
        cypher += " RETURN count(r0) AS count"
        return cypher, params

    async def add_node(
        self, node: Union[DataPoint, str], properties: Optional[Dict[str, Any]] = None
    ) -> None:
        if isinstance(node, str):
            props = dict(properties or {})
            props.setdefault("id", node)
            await self.add_nodes([(node, props)])
        else:
            await self.add_nodes([node])

    async def add_nodes(
        self,
        nodes: Union[List[Node], List[DataPoint]],
        source_ref_key: Optional[str] = None,
        pipeline_run_id: Optional[str] = None,
    ) -> None:
        if not nodes:
            return

        rows = self._merge_duplicate_node_rows([self._node_to_row(node) for node in nodes])
        rows = await self._merge_existing_node_belongs_to_set(rows)
        try:
            await self._run_bound_batches(
                rows,
                "_cognee_nodes",
                """
                UNWIND BIND('{logical_name}') AS row
                MERGE (n:Node {{id: row.id}})
                SET n.name = row.name,
                    n.type = row.type,
                    n.properties = row.properties,
                    n.created_at = coalesce(n.created_at, row.created_at),
                    n.updated_at = row.updated_at
                """,
                self.write_batch_size,
            )
        except ImportError:
            statements = [
                self._node_batch_statement(batch)
                for batch in self._chunks(rows, FALLBACK_WRITE_BATCH_SIZE)
            ]
            await self._run_in_tx(statements)

    async def delete_node(self, node_id: str) -> None:
        await self._run(
            """
            MATCH (n:Node)
            WHERE n.id = $id
            DETACH DELETE n
            """,
            {"id": str(node_id)},
        )

    async def delete_nodes(self, node_ids: List[str]) -> None:
        if not node_ids:
            return
        await self._run(
            """
            MATCH (n:Node)
            WHERE n.id IN $ids
            DETACH DELETE n
            """,
            {"ids": [str(node_id) for node_id in node_ids]},
        )

    async def remove_belongs_to_set_tags(
        self,
        tags: List[str],
        node_ids: Optional[List[str]] = None,
    ) -> None:
        if not tags:
            return None
        if node_ids is not None and not node_ids:
            return None

        tag_set = {str(tag) for tag in tags}
        params: Dict[str, Any] = {}
        where_clause = ""
        if node_ids is not None:
            params["ids"] = [str(node_id) for node_id in node_ids]
            where_clause = "WHERE n.id IN $ids"

        rows = await self._collect_rows(
            f"""
            MATCH (n:Node)
            {where_clause}
            RETURN n.id, n.properties
            """,
            params,
            columns=(1,),
        )

        statements: List[Tuple[str, Optional[dict]]] = []
        for row in rows:
            if not row or len(row) < 2 or not row[0]:
                continue
            properties = _json_object(row[1])
            current = _belongs_to_set_tags(properties.get(BELONGS_TO_SET_PROPERTY))
            if not any(tag in tag_set for tag in current):
                continue
            properties[BELONGS_TO_SET_PROPERTY] = [
                tag for tag in current if tag not in tag_set
            ]
            statements.append(
                (
                    """
                    MATCH (n:Node)
                    WHERE n.id = $id
                    SET n.properties = $properties
                    """,
                    {
                        "id": str(row[0]),
                        "properties": json.dumps(properties, cls=JSONEncoder),
                    },
                )
            )

        relationship_type = self._relationship_type_pattern(BELONGS_TO_SET_PROPERTY)
        edge_conditions = ["node_set.name IN $tags"]
        edge_params: Dict[str, Any] = {"tags": sorted(tag_set)}
        if node_ids is not None:
            edge_conditions.append("node.id IN $ids")
            edge_params["ids"] = [str(node_id) for node_id in node_ids]
        statements.append(
            (
                f"""
                MATCH (node:Node)-[r:{relationship_type}]->(node_set:Node)
                WHERE {" AND ".join(edge_conditions)}
                DELETE r
                """,
                edge_params,
            )
        )

        await self._run_in_tx(statements)
        return None

    async def get_node(self, node_id: str) -> Optional[NodeData]:
        rows = await self.query(
            """
            MATCH (n:Node)
            WHERE n.id = $id
            RETURN {
                id: n.id,
                name: n.name,
                type: n.type,
                properties: n.properties
            }
            """,
            {"id": str(node_id)},
        )
        if not rows:
            return None
        return self._parse_node(rows[0][0])

    async def get_nodes(self, node_ids: List[str]) -> List[NodeData]:
        if not node_ids:
            return []
        rows = await self.query(
            """
            MATCH (n:Node)
            WHERE n.id IN $ids
            RETURN {
                id: n.id,
                name: n.name,
                type: n.type,
                properties: n.properties
            }
            """,
            {"ids": [str(node_id) for node_id in node_ids]},
        )
        return [self._parse_node(row[0]) for row in rows if row and row[0]]

    async def add_edge(
        self,
        source_id: str,
        target_id: str,
        relationship_name: str,
        properties: Optional[Dict[str, Any]] = None,
    ) -> None:
        await self.add_edges([(source_id, target_id, relationship_name, properties or {})])

    async def add_edges(
        self,
        edges: Union[List[EdgeData], List[Tuple[str, str, str, Optional[Dict[str, Any]]]]],
        source_ref_key: Optional[str] = None,
        pipeline_run_id: Optional[str] = None,
    ) -> None:
        if not edges:
            return

        rows = [self._edge_to_row(edge) for edge in edges]
        typed_rows = self._group_rows_by_relationship_type(rows)
        try:
            groups: List[Tuple[List[Dict[str, Any]], str, str, int]] = []
            for relationship_type, relationship_rows in typed_rows.items():
                relationship_pattern = self._relationship_type_identifier(relationship_type)
                groups.append(
                    (
                        relationship_rows,
                        "_cognee_edges",
                        f"""
                        UNWIND BIND('{{logical_name}}') AS row
                        MATCH (source:Node {{{{id: row.source_id}}}})
                        MATCH (target:Node {{{{id: row.target_id}}}})
                        MERGE (source)-[r:{relationship_pattern}]->(target)
                        SET r.properties = row.properties,
                            r.created_at = coalesce(r.created_at, row.created_at),
                            r.updated_at = row.updated_at
                        """,
                        self.edge_write_batch_size,
                    )
                )
            await self._run_bound_batch_groups(groups)
        except ImportError:
            statements = []
            for relationship_type, relationship_rows in typed_rows.items():
                statements.extend(
                    self._edge_batch_statement(batch, relationship_type)
                    for batch in self._chunks(relationship_rows, FALLBACK_EDGE_WRITE_BATCH_SIZE)
                )
            await self._run_in_tx(statements)
        self._record_relationship_types(rows)

    async def delete_edge_triples(self, edges) -> None:
        if not edges:
            return
        statements = []
        for edge in edges:
            relationship_name = str(edge.relationship_name)
            relationship_type = self._relationship_type_pattern(relationship_name)
            statements.append(
                (
                    f"""
                    MATCH (source:Node)-[r:{relationship_type}]->(target:Node)
                    WHERE source.id = $source_id
                        AND target.id = $target_id
                    DELETE r
                    """,
                    {
                        "source_id": str(edge.source_id),
                        "target_id": str(edge.target_id),
                    },
                )
            )
        await self._run_in_tx(statements)

    async def has_edge(self, source_id: str, target_id: str, relationship_name: str) -> bool:
        relationship_type = self._relationship_type_pattern(relationship_name)
        rows = await self.query(
            f"""
            MATCH (source:Node)-[r:{relationship_type}]->(target:Node)
            WHERE source.id = $source_id
                AND target.id = $target_id
            RETURN count(r) AS count
            """,
            {
                "source_id": str(source_id),
                "target_id": str(target_id),
            },
        )
        return bool(rows and rows[0][0] > 0)

    async def has_edges(self, edges: List[EdgeData]) -> List[EdgeData]:
        if not edges:
            return []
        rows = [
            {
                "source_id": str(edge[0]),
                "target_id": str(edge[1]),
                "relationship_name": str(edge[2]),
            }
            for edge in edges
        ]
        typed_rows = self._group_rows_by_relationship_type(rows)
        existing = set()
        for relationship_type, relationship_rows in typed_rows.items():
            relationship_pattern = self._relationship_type_identifier(relationship_type)
            result_rows = await self.query(
                f"""
                MATCH (source:Node)-[r:{relationship_pattern}]->(target:Node)
                WHERE source.id IN $source_ids AND target.id IN $target_ids
                RETURN source.id, target.id
                """,
                {
                    "source_ids": sorted({row["source_id"] for row in relationship_rows}),
                    "target_ids": sorted({row["target_id"] for row in relationship_rows}),
                },
            )
            existing.update(
                (str(source_id), str(target_id), relationship_type)
                for source_id, target_id in result_rows
            )
        return [
            (str(edge[0]), str(edge[1]), str(edge[2]))
            for edge in edges
            if (str(edge[0]), str(edge[1]), str(edge[2])) in existing
        ]

    async def get_edges(self, node_id: str) -> List[Tuple[Dict[str, Any], str, Dict[str, Any]]]:
        rows = await self.query(
            """
            MATCH (n:Node)-[r]-(m:Node)
            WHERE n.id = $node_id
            RETURN {
                id: n.id,
                name: n.name,
                type: n.type,
                properties: n.properties
            },
            type(r) AS relationship_name,
            {
                id: m.id,
                name: m.name,
                type: m.type,
                properties: m.properties
            }
            """,
            {"node_id": str(node_id)},
        )
        return [
            (
                self._parse_node(row[0]),
                str(row[1]),
                self._parse_node(row[2]),
            )
            for row in rows
            if row and len(row) == 3
        ]

    async def get_neighbors(self, node_id: str) -> List[NodeData]:
        rows = await self.query(
            """
            MATCH (n:Node)-[r]-(m:Node)
            WHERE n.id = $id
            RETURN DISTINCT {
                id: m.id,
                name: m.name,
                type: m.type,
                properties: m.properties
            }
            """,
            {"id": str(node_id)},
        )
        return [self._parse_node(row[0]) for row in rows if row and row[0]]

    async def get_predecessors(
        self, node_id: Union[str, UUID], edge_label: Optional[str] = None
    ) -> List[NodeData]:
        if edge_label:
            relationship_type = self._relationship_type_pattern(edge_label)
            rows = await self.query(
                f"""
                MATCH (n:Node)<-[r:{relationship_type}]-(m:Node)
                WHERE n.id = $id
                RETURN {{
                    id: m.id,
                    name: m.name,
                    type: m.type,
                    properties: m.properties
                }}
                """,
                {"id": str(node_id)},
            )
        else:
            rows = await self.query(
                """
                MATCH (n:Node)<-[r]-(m:Node)
                WHERE n.id = $id
                RETURN {
                    id: m.id,
                    name: m.name,
                    type: m.type,
                    properties: m.properties
                }
                """,
                {"id": str(node_id)},
            )
        return [self._parse_node(row[0]) for row in rows if row and row[0]]

    async def get_successors(
        self, node_id: Union[str, UUID], edge_label: Optional[str] = None
    ) -> List[NodeData]:
        if edge_label:
            relationship_type = self._relationship_type_pattern(edge_label)
            rows = await self.query(
                f"""
                MATCH (n:Node)-[r:{relationship_type}]->(m:Node)
                WHERE n.id = $id
                RETURN {{
                    id: m.id,
                    name: m.name,
                    type: m.type,
                    properties: m.properties
                }}
                """,
                {"id": str(node_id)},
            )
        else:
            rows = await self.query(
                """
                MATCH (n:Node)-[r]->(m:Node)
                WHERE n.id = $id
                RETURN {
                    id: m.id,
                    name: m.name,
                    type: m.type,
                    properties: m.properties
                }
                """,
                {"id": str(node_id)},
            )
        return [self._parse_node(row[0]) for row in rows if row and row[0]]

    async def get_connections(
        self, node_id: Union[str, UUID]
    ) -> List[Tuple[NodeData, Dict[str, Any], NodeData]]:
        rows = await self.query(
            """
            MATCH (n:Node)-[r]-(m:Node)
            WHERE n.id = $node_id
            RETURN {
                id: n.id,
                name: n.name,
                type: n.type,
                properties: n.properties
            },
            type(r) AS relationship_type,
            r.properties AS relationship_properties,
            {
                id: m.id,
                name: m.name,
                type: m.type,
                properties: m.properties
            }
            """,
            {"node_id": str(node_id)},
        )
        connections = []
        for row in rows:
            if row and len(row) == 4:
                relationship_name = str(row[1])
                edge = _json_object(row[2])
                edge.setdefault("relationship_name", relationship_name)
                edge.setdefault("relationship_type", relationship_name)
                connections.append((self._parse_node(row[0]), edge, self._parse_node(row[3])))
        return connections

    def _get_graph_data_sync(self) -> Tuple[List[Node], List[EdgeData]]:
        node_rows = self._collect_rows_sync(
            """
            MATCH (n:Node)
            RETURN n.id, n.name, n.type, n.properties
            """,
            columns=(3,),
        )
        nodes = [self._node_from_columns(*row) for row in node_rows if row and row[0]]
        if not nodes:
            return [], []

        edge_rows = self._collect_rows_sync(
            """
            MATCH (source:Node)-[r]->(target:Node)
            RETURN source.id, target.id,
                   type(r) AS relationship_name,
                   r.properties AS relationship_properties
            """,
            columns=(3,),
        )
        edges = [
            self._edge_from_columns(row[0], row[1], row[2], row[3])
            for row in edge_rows
            if row and len(row) >= 4
        ]

        if not edges:
            for node_id, _ in nodes:
                edges.append(
                    (
                        node_id,
                        node_id,
                        "SELF",
                        {
                            "relationship_name": "SELF",
                            "relationship_type": "SELF",
                            "vector_distance": 0.0,
                        },
                    )
                )

        return nodes, edges

    async def get_graph_data(self) -> Tuple[List[Node], List[EdgeData]]:
        return await self._execute_serialized(self._get_graph_data_sync)

    async def get_neighborhood(
        self,
        node_ids: List[str],
        depth: int = 1,
        edge_types: Optional[List[str]] = None,
    ) -> Tuple[List[Node], List[EdgeData]]:
        if not node_ids:
            return [], []
        if depth < 1:
            raise ValueError("depth must be >= 1")

        seed_ids = sorted({str(node_id) for node_id in node_ids})
        if int(depth) == 1:
            relationship_pattern = self._fixed_relationship_pattern(edge_types)
        else:
            relationship_pattern = self._varlen_relationship_pattern(
                edge_types, int(depth)
            )
        rows = await self._collect_rows(
            f"""
            MATCH (seed:Node)-{relationship_pattern}-(neighbor:Node)
            WHERE seed.id IN $ids
            RETURN DISTINCT neighbor.id
            """,
            {"ids": seed_ids},
        )
        visited = {
            *seed_ids,
            *(str(row[0]) for row in rows if row and row[0]),
        }
        return await self._graph_data_for_ids(sorted(visited), require_both_endpoints=True)

    async def get_nodeset_subgraph(
        self,
        node_type: Type[Any],
        node_name: List[str],
        node_name_filter_operator: str = "OR",
    ) -> Tuple[List[Node], List[EdgeData]]:
        label = node_type.__name__
        primary_rows = await self.query(
            """
            UNWIND $names AS wantedName
            MATCH (n:Node)
            WHERE n.type = $label AND n.name = wantedName
            RETURN DISTINCT n.id
            """,
            {"names": node_name, "label": label},
        )
        primary_ids = [row[0] for row in primary_rows if row and row[0]]
        if not primary_ids:
            return [], []

        neighbor_ids = await self._neighbor_ids_for_ids(
            primary_ids,
            require_all_primary=node_name_filter_operator != "OR",
        )
        all_ids = sorted({*primary_ids, *neighbor_ids})
        return await self._graph_data_for_ids(all_ids, require_both_endpoints=True)

    async def _graph_data_for_ids(
        self, node_ids: List[str], require_both_endpoints: bool
    ) -> Tuple[List[Node], List[EdgeData]]:
        if not node_ids:
            return [], []

        node_rows = await self._collect_rows(
            """
            MATCH (n:Node)
            WHERE n.id IN $ids
            RETURN n.id, n.name, n.type, n.properties
            """,
            {"ids": node_ids},
            columns=(3,),
        )
        nodes = [self._node_from_columns(*row) for row in node_rows if row and row[0]]
        if not nodes:
            return [], []

        endpoint_condition = (
            "source.id IN $ids AND target.id IN $ids"
            if require_both_endpoints
            else "source.id IN $ids OR target.id IN $ids"
        )
        edges = await self._relationship_edges_for_filter(
            endpoint_condition,
            {"ids": node_ids},
        )
        return nodes, edges

    async def _adjacent_edges_for_ids(
        self,
        node_ids: List[str],
        edge_types: Optional[List[str]] = None,
    ) -> List[EdgeData]:
        if not node_ids:
            return []

        if not edge_types:
            rows = await self._collect_rows(
                """
                MATCH (source:Node)-[r]->(target:Node)
                WHERE source.id IN $ids OR target.id IN $ids
                RETURN source.id, target.id
                """,
                {"ids": [str(node_id) for node_id in node_ids]},
            )
            return [
                (str(row[0]), str(row[1]), "", {})
                for row in rows
                if row and len(row) >= 2
            ]

        return await self._relationship_edges_for_filter(
            "source.id IN $ids OR target.id IN $ids",
            {"ids": [str(node_id) for node_id in node_ids]},
            edge_types,
        )

    async def get_id_filtered_graph_data(self, target_ids: list[str]):
        if not target_ids:
            return [], []
        if not all(isinstance(item, str) for item in target_ids):
            raise ValueError("target_ids must be a list of strings")

        return await self._relationship_edges_with_nodes_for_filter(
            "source.id IN $target_ids OR target.id IN $target_ids",
            {"target_ids": target_ids},
        )

    async def get_filtered_graph_data(
        self, attribute_filters: List[Dict[str, List[Union[str, int]]]]
    ):
        if not attribute_filters:
            return [], []

        filters = [
            (attr, values)
            for filter_dict in attribute_filters
            for attr, values in filter_dict.items()
            if values
        ]
        if not filters:
            return [], []

        nodes, edges = await self.get_graph_data()
        filtered_nodes = []
        for node in nodes:
            props = node[1]
            if all(props.get(attr) in values for attr, values in filters):
                filtered_nodes.append(node)

        filtered_ids = {node_id for node_id, _ in filtered_nodes}
        filtered_edges = [
            edge for edge in edges if edge[0] in filtered_ids and edge[1] in filtered_ids
        ]
        return filtered_nodes, filtered_edges

    async def get_graph_metrics(self, include_optional: bool = False) -> Dict[str, Any]:
        nodes, edges = await self.get_graph_data()
        real_edges = [edge for edge in edges if edge[2] != "SELF"]
        num_nodes = len(nodes)
        num_edges = len(real_edges)

        try:
            import networkx as nx

            graph = nx.Graph()
            graph.add_nodes_from(node_id for node_id, _ in nodes)
            graph.add_edges_from((source, target) for source, target, _, _ in real_edges)
            component_sizes = [len(component) for component in nx.connected_components(graph)]
            optional = {
                "num_selfloops": nx.number_of_selfloops(graph),
                "diameter": -1,
                "avg_shortest_path_length": -1,
                "avg_clustering": nx.average_clustering(graph) if num_nodes else -1,
            }
            if include_optional and num_nodes:
                path_lengths = [
                    length
                    for component in nx.connected_components(graph)
                    for lengths in nx.all_pairs_shortest_path_length(graph.subgraph(component))
                    for length in lengths[1].values()
                ]
                optional["diameter"] = max(path_lengths) if path_lengths else -1
                optional["avg_shortest_path_length"] = (
                    sum(path_lengths) / len(path_lengths) if path_lengths else -1
                )
        except Exception:
            component_sizes = [num_nodes] if num_nodes else []
            optional = {
                "num_selfloops": -1,
                "diameter": -1,
                "avg_shortest_path_length": -1,
                "avg_clustering": -1,
            }

        if not include_optional:
            optional = {
                "num_selfloops": -1,
                "diameter": -1,
                "avg_shortest_path_length": -1,
                "avg_clustering": -1,
            }

        return {
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "mean_degree": (2 * num_edges) / num_nodes if num_nodes else None,
            "edge_density": num_edges / (num_nodes * (num_nodes - 1)) if num_nodes > 1 else 0,
            "num_connected_components": len(component_sizes),
            "sizes_of_connected_components": component_sizes,
            **optional,
        }

    async def delete_graph(self) -> None:
        await self._run("MATCH (n) DETACH DELETE n")
        self._relationship_type_names_cache.clear()
        self._relationship_type_names_loaded = True

    async def get_disconnected_nodes(self) -> List[str]:
        nodes, edges = await self.get_graph_data()
        connected_ids = {
            node_id
            for source_id, target_id, relationship_name, _ in edges
            if relationship_name != "SELF"
            for node_id in (source_id, target_id)
        }
        return [node_id for node_id, _ in nodes if node_id not in connected_ids]

    async def get_degree_one_nodes(self, node_type: str) -> List[NodeData]:
        nodes, edges = await self.get_graph_data()
        degrees: Dict[str, int] = {}
        for source_id, target_id, relationship_name, _ in edges:
            if relationship_name == "SELF":
                continue
            degrees[source_id] = degrees.get(source_id, 0) + 1
            degrees[target_id] = degrees.get(target_id, 0) + 1
        return [
            props
            for node_id, props in nodes
            if props.get("type") == node_type and degrees.get(node_id, 0) == 1
        ]

    async def get_model_independent_graph_data(self) -> Dict[str, List[str]]:
        node_rows = await self.query("MATCH (n:Node) RETURN DISTINCT n.type")
        rel_rows = await self.query(
            """
            MATCH ()-[r]->()
            RETURN DISTINCT type(r) AS relationship_type
            """
        )
        relationship_types = {str(row[0]) for row in rel_rows if row and row[0]}
        return {
            "node_labels": sorted({row[0] for row in node_rows if row and row[0]}),
            "relationship_types": sorted(relationship_types),
        }

    async def get_document_subgraph(self, data_id: str):
        return await self.get_id_filtered_graph_data([str(data_id)])

    async def _get_node_float_property(
        self, node_ids: List[str], key: str, default: float
    ) -> Dict[str, float]:
        nodes = await self.get_nodes([node_id for node_id in node_ids if node_id])
        result: Dict[str, float] = {}
        for node in nodes:
            node_id = node.get("id")
            if not isinstance(node_id, str):
                continue
            try:
                result[node_id] = float(node.get(key, default))
            except (TypeError, ValueError):
                result[node_id] = default
        return result

    async def _set_node_float_property(
        self, updates: Dict[str, float], key: str
    ) -> Dict[str, bool]:
        result = {node_id: False for node_id in updates}
        statements = []
        for node_id, value in updates.items():
            node = await self.get_node(node_id)
            if not node:
                continue
            props = dict(node)
            props.pop("id", None)
            props.pop("name", None)
            props.pop("type", None)
            props[key] = float(value)
            statements.append(
                (
                    """
                    MATCH (n:Node)
                    WHERE n.id = $id
                    SET n.properties = $properties
                    """,
                    {"id": node_id, "properties": json.dumps(props, cls=JSONEncoder)},
                )
            )
            result[node_id] = True
        if statements:
            await self._run_in_tx(statements)
        return result

    async def get_node_feedback_weights(self, node_ids: List[str]) -> Dict[str, float]:
        return await self._get_node_float_property(node_ids, "feedback_weight", 0.5)

    async def set_node_feedback_weights(
        self, node_feedback_weights: Dict[str, float]
    ) -> Dict[str, bool]:
        return await self._set_node_float_property(node_feedback_weights, "feedback_weight")

    async def get_node_frequency_weights(self, node_ids: List[str]) -> Dict[str, float]:
        return await self._get_node_float_property(node_ids, "frequency_weight", 0.0)

    async def set_node_frequency_weights(
        self, node_frequency_weights: Dict[str, float]
    ) -> Dict[str, bool]:
        return await self._set_node_float_property(node_frequency_weights, "frequency_weight")

    async def get_node_truth_state(self, node_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        nodes = await self.get_nodes([node_id for node_id in node_ids if node_id])
        result: Dict[str, Dict[str, Any]] = {}
        for node in nodes:
            node_id = node.get("id")
            if not isinstance(node_id, str):
                continue
            alignment = node.get("truth_alignment", [])
            result[node_id] = {
                "truth_alignment": list(alignment) if isinstance(alignment, (list, tuple)) else [],
                "truth_epoch": node.get("truth_epoch"),
            }
        return result

    async def set_node_truth_state(
        self, node_truth_state: Dict[str, Dict[str, Any]]
    ) -> Dict[str, bool]:
        result = {node_id: False for node_id in node_truth_state}
        statements = []
        for node_id, state in node_truth_state.items():
            node = await self.get_node(node_id)
            if not node:
                continue
            props = dict(node)
            props.pop("id", None)
            props.pop("name", None)
            props.pop("type", None)
            props["truth_alignment"] = state.get("truth_alignment", [])
            props["truth_epoch"] = state.get("truth_epoch")
            statements.append(
                (
                    """
                    MATCH (n:Node)
                    WHERE n.id = $id
                    SET n.properties = $properties
                    """,
                    {"id": node_id, "properties": json.dumps(props, cls=JSONEncoder)},
                )
            )
            result[node_id] = True
        if statements:
            await self._run_in_tx(statements)
        return result

    async def _get_edge_float_property(
        self, edge_object_ids: List[str], key: str, default: float
    ) -> Dict[str, float]:
        requested = {edge_id for edge_id in edge_object_ids if edge_id}
        _, edges = await self.get_graph_data()
        result: Dict[str, float] = {}
        for _, _, _, props in edges:
            edge_object_id = props.get("edge_object_id")
            if edge_object_id in requested:
                try:
                    result[edge_object_id] = float(props.get(key, default))
                except (TypeError, ValueError):
                    result[edge_object_id] = default
        return result

    async def _set_edge_float_property(
        self, updates: Dict[str, float], key: str
    ) -> Dict[str, bool]:
        result = {edge_id: False for edge_id in updates}
        _, edges = await self.get_graph_data()
        statements = []
        for source_id, target_id, relationship_name, props in edges:
            edge_object_id = props.get("edge_object_id")
            if edge_object_id not in updates:
                continue
            props = dict(props)
            props[key] = float(updates[edge_object_id])
            relationship_type = self._relationship_type_pattern(relationship_name)
            statements.append(
                (
                    f"""
                    MATCH (source:Node)-[r:{relationship_type}]->(target:Node)
                    WHERE source.id = $source_id
                        AND target.id = $target_id
                    SET r.properties = $properties
                    """,
                    {
                        "source_id": source_id,
                        "target_id": target_id,
                        "properties": json.dumps(props, cls=JSONEncoder),
                    },
                )
            )
            result[edge_object_id] = True
        if statements:
            await self._run_in_tx(statements)
        return result

    async def get_edge_feedback_weights(self, edge_object_ids: List[str]) -> Dict[str, float]:
        return await self._get_edge_float_property(edge_object_ids, "feedback_weight", 0.5)

    async def set_edge_feedback_weights(
        self, edge_feedback_weights: Dict[str, float]
    ) -> Dict[str, bool]:
        return await self._set_edge_float_property(edge_feedback_weights, "feedback_weight")

    async def get_edge_frequency_weights(self, edge_object_ids: List[str]) -> Dict[str, float]:
        return await self._get_edge_float_property(edge_object_ids, "frequency_weight", 0.0)

    async def set_edge_frequency_weights(
        self, edge_frequency_weights: Dict[str, float]
    ) -> Dict[str, bool]:
        return await self._set_edge_float_property(edge_frequency_weights, "frequency_weight")
