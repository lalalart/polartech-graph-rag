"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

from collections import defaultdict

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    entities: dict[str, Entity] = {}
    node_chunks: dict[str, set[str]] = defaultdict(set)
    edge_chunks: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for result in results:
        for entity in result.entities:
            entities.setdefault(entity.node_id, entity)
            node_chunks[entity.node_id].add(result.chunk_id)
        for relation in result.relations:
            if not relation.matches_schema():
                continue
            for end in (relation.subject, relation.object):
                entities.setdefault(end.node_id, end)
                node_chunks[end.node_id].add(result.chunk_id)
            edge_chunks[(relation.subject.node_id, relation.type, relation.object.node_id)].add(result.chunk_id)

    graph = nx.DiGraph(conflicts=0)
    for node_id, entity in sorted(entities.items()):
        graph.add_node(node_id, type=entity.type, name=entity.name, sources=sorted(node_chunks[node_id]))
    for (source, kind, target), chunks in sorted(edge_chunks.items()):
        # По схеме пара типов концов однозначно задаёт тип связи, поэтому одного ребра на пару узлов хватает.
        graph.add_edge(source, target, type=kind, weight=len(chunks), sources=sorted(chunks))

    graph.graph["conflicts"] = _resolve_opposite_replacements(graph)
    return graph


def _resolve_opposite_replacements(graph: nx.DiGraph) -> int:
    """Убирает встречные замены деталей и возвращает число таких конфликтов."""
    conflicts = 0
    pairs = {
        tuple(sorted((u, v)))
        for u, v, data in graph.edges(data=True)
        if data["type"] == "REPLACED_BY" and graph.has_edge(v, u) and graph.edges[v, u]["type"] == "REPLACED_BY"
    }
    for a, b in sorted(pairs):
        conflicts += 1
        forward, backward = graph.edges[a, b]["weight"], graph.edges[b, a]["weight"]
        if forward > backward:
            graph.remove_edge(b, a)
        elif backward > forward:
            graph.remove_edge(a, b)
        else:
            graph.remove_edge(a, b)
            graph.remove_edge(b, a)
    return conflicts
