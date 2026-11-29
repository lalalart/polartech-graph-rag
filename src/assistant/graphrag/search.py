"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
import re
from itertools import combinations

import networkx as nx

from assistant.graphrag.textmatch import find_names_loose
from assistant.infra.grounding import code_type, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

NOT_FOUND = "В базе знаний не найдено."
MAX_FACT_CHARS = 8000
MAX_PATH = 3
NEIGHBOURHOOD = 2
MAX_PARTIALS = 8

# Порядок связей в окрестности: сначала те, что чаще всего нужны диспетчеру.
TYPE_PRIORITY = {
    "FIXED_BY": 0,
    "REPLACED_BY": 1,
    "INDICATES": 2,
    "IS_A": 3,
    "SUPPLIED_BY": 4,
    "HAS_PART": 5,
    "BELONGS_TO": 6,
    "FAILED": 7,
}

LOCAL_SYSTEM = (
    "Ты ассистент диспетчера сервисной службы «ПолярТех». Отвечай на вопрос только по пронумерованным фактам "
    "из графа знаний. Как читать факты:\n"
    "- A -HAS_PART-> B: в модели A установлена деталь B\n"
    "- A -IS_A-> B: деталь A является узлом вида B\n"
    "- A -REPLACED_BY-> B: деталь A снята с производства и заменена деталью B\n"
    "- A -SUPPLIED_BY-> B: деталь A поставляет B\n"
    "- A -INDICATES-> B: ошибка A указывает на отказ узла B\n"
    "- A -FIXED_BY-> B: ошибка A устраняется по регламенту B\n"
    "- A -BELONGS_TO-> B: модель A входит в линейку B\n"
    "- A -FAILED-> B: в отчётах о выезде у модели A отказывал узел B\n"
    "Если деталь снята с производства, называй последнюю деталь цепочки замен: заказывать нужно её. "
    "Коды пиши точно как в фактах. Отвечай кратко, одним-двумя предложениями. "
    "Если в фактах нет ответа, напиши: «в базе знаний не найдено»."
)

MAP_SYSTEM = (
    "Ты помогаешь ответить на обзорный вопрос о сервисной службе «ПолярТех» по сводке одного фрагмента графа "
    "знаний. Ответь на вопрос только по этой сводке, числа и коды переноси точно. Оцени, насколько сводка "
    "помогает ответить, целым числом от 0 до 10: 0 – в сводке нет ничего по вопросу. "
    'Верни JSON вида {"answer": "...", "score": 7}.'
)

REDUCE_SYSTEM = (
    "Ты объединяешь частичные ответы по разным фрагментам графа знаний сервисной службы «ПолярТех» в один ответ "
    "на обзорный вопрос. Опирайся на ответы с большей оценкой и на конкретные числа, коды и числа переноси "
    "точно, ничего не придумывай. Подсчёт по всей линейке точнее отказов одного фрагмента: при расхождении "
    "бери число побольше из подсчёта по линейке. Отвечай кратко по-русски. "
    "Если ответа нет, напиши: «в базе знаний не найдено»."
)


_NON_ANSWER = re.compile(r"\s*(?:в сводке\s+|сводка\s+|в базе знаний\s+)?(?:не |нет )", re.IGNORECASE)


def _refusal() -> Answer:
    return Answer(NOT_FOUND, refused=True)


def _docs(chunk_ids) -> list[str]:
    return list(dict.fromkeys(chunk_id.split("#")[0] for chunk_id in chunk_ids))


def _oriented(graph: nx.DiGraph, a: str, b: str) -> tuple[str, str]:
    return (a, b) if graph.has_edge(a, b) else (b, a)


def _anchors(question: str, kb: KnowledgeBase) -> list[str] | None:
    """Опорные узлы вопроса. None, если в вопросе есть код, которого нет в графе."""
    anchors: list[str] = []
    for code in find_codes(question):
        node = f"{code_type(code)}:{code}"
        if node not in kb.graph:
            return None
        anchors.append(node)
    for kind, name in find_names_loose(question, kb.vocabulary):
        node = f"{kind}:{name}"
        if node in kb.graph:
            anchors.append(node)
    return list(dict.fromkeys(anchors))


def _chain_edges(graph: nx.DiGraph, part: str) -> list[tuple[str, str]]:
    """Цепочка замен от детали и поставщики каждой детали цепочки."""
    edges, seen, current = [], {part}, part
    while True:
        for _, supplier, data in graph.out_edges(current, data=True):
            if data["type"] == "SUPPLIED_BY":
                edges.append((current, supplier))
        nxt = [v for _, v, d in graph.out_edges(current, data=True) if d["type"] == "REPLACED_BY" and v not in seen]
        if not nxt:
            return edges
        edges.append((current, nxt[0]))
        seen.add(nxt[0])
        current = nxt[0]


def _undirected(graph: nx.DiGraph) -> nx.Graph:
    """Неориентированная копия с порядком соседей как в графе.

    Представление `to_undirected(as_view=True)` перебирает соседей через объединение множеств, и порядок
    зависит от случайного хеша строк в процессе. Тогда пути одной длины идут в разном порядке, запрос
    к модели меняется от запуска к запуску и кеш перестаёт срабатывать.
    """
    undirected = nx.Graph()
    undirected.add_nodes_from(graph)
    undirected.add_edges_from(graph.edges())
    return undirected


def _path_edges(graph: nx.DiGraph, anchors: list[str]) -> list[tuple[str, str]]:
    undirected = _undirected(graph)
    paths = []
    for a, b in combinations(anchors, 2):
        paths += nx.all_simple_paths(undirected, a, b, cutoff=MAX_PATH)
    paths.sort(key=len)
    ranked: dict[tuple[str, str], float] = {}
    for path in paths:
        for x, y in zip(path, path[1:], strict=False):
            ranked.setdefault(_oriented(graph, x, y), len(path) - 1)
    parts = [n for edge in ranked for n in edge if graph.nodes[n]["type"] == "Part"]
    for part in dict.fromkeys(parts):
        for edge in _chain_edges(graph, part):
            ranked.setdefault(edge, 1.5)  # замены важнее длинных путей
    return sorted(ranked, key=lambda edge: ranked[edge])


def _neighbourhood_edges(graph: nx.DiGraph, anchor: str) -> list[tuple[str, str]]:
    undirected = _undirected(graph)
    depth = {anchor: 0}
    frontier = [anchor]
    for level in range(1, NEIGHBOURHOOD + 1):
        nxt = []
        for node in frontier:
            for neighbour in sorted(undirected.neighbors(node)):
                if neighbour not in depth:
                    depth[neighbour] = level
                    nxt.append(neighbour)
        frontier = nxt
    ranked: dict[tuple[str, str], tuple] = {}
    for node, level in depth.items():
        if level >= NEIGHBOURHOOD:
            continue
        for neighbour in undirected.neighbors(node):
            if neighbour in depth:
                edge = _oriented(graph, node, neighbour)
                data = graph.edges[edge]
                key = (max(depth[edge[0]], depth[edge[1]]), TYPE_PRIORITY.get(data["type"], 9), -data["weight"], edge)
                ranked.setdefault(edge, key)
    parts = [n for n in depth if graph.nodes[n]["type"] == "Part"]
    for part in parts:
        for edge in _chain_edges(graph, part):
            ranked.setdefault(edge, (1.5, 0, 0, edge))
    return sorted(ranked, key=lambda edge: ranked[edge])


def _fact(graph: nx.DiGraph, edge: tuple[str, str]) -> str:
    data = graph.edges[edge]
    text = f"{graph.nodes[edge[0]]['name']} -{data['type']}-> {graph.nodes[edge[1]]['name']}"
    if data["type"] == "FAILED":
        text += f" (отказов в отчётах: {data['weight']})"
    return text


def _latest_replacements(graph: nx.DiGraph, text: str, edges: list[tuple[str, str]]) -> str:
    """Если ответ называет снятую деталь, но не её актуальную замену, дописывает замену из графа."""
    notes = []
    mentioned = list(dict.fromkeys(find_codes(text)))
    for code in mentioned:
        node = f"Part:{code}" if code_type(code) == "Part" else None
        if not node or node not in graph:
            continue
        chain = [node]
        while True:
            nxt = [v for _, v, d in graph.out_edges(chain[-1], data=True) if d["type"] == "REPLACED_BY"]
            if not nxt or nxt[0] in chain:
                break
            chain.append(nxt[0])
        if len(chain) > 1 and graph.nodes[chain[-1]]["name"] not in mentioned:
            if any(edge in edges for edge in zip(chain, chain[1:], strict=False)):
                notes.append(" -> ".join(graph.nodes[n]["name"] for n in chain))
    if not notes:
        return text
    return f"{text.rstrip()} Актуальная замена по бюллетеням: {'; '.join(notes)}."


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    anchors = _anchors(question, kb)
    if not anchors:
        return _refusal()
    graph = kb.graph
    edges = _path_edges(graph, anchors) if len(anchors) > 1 else _neighbourhood_edges(graph, anchors[0])
    facts, used, size = [], [], 0
    for edge in edges:
        fact = _fact(graph, edge)
        line = f"{len(facts) + 1}. {fact}"
        if size + len(line) + 1 > MAX_FACT_CHARS:
            break
        facts.append(fact)
        used.append(edge)
        size += len(line) + 1
    if not facts:
        return _refusal()
    numbered = "\n".join(f"{number}. {fact}" for number, fact in enumerate(facts, start=1))
    reply = llm.chat(
        [
            {"role": "system", "content": LOCAL_SYSTEM},
            {"role": "user", "content": f"Факты:\n{numbered}\n\nВопрос: {question}"},
        ],
        max_tokens=400,
    )
    text = _latest_replacements(graph, reply.content.strip(), used) if reply.content.strip() else NOT_FOUND
    sources = _docs(chunk for edge in used for chunk in graph.edges[edge]["sources"])
    return Answer(text, sources=sources, facts=facts, refused="не найдено" in text.lower())


def _parse_partial(content: str) -> tuple[str, int] | None:
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    answer, score = data.get("answer"), data.get("score")
    if not isinstance(answer, str) or isinstance(score, bool) or not isinstance(score, int):
        return None
    return answer.strip(), max(0, min(10, score))


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    if any(f"{code_type(code)}:{code}" not in kb.graph for code in find_codes(question)):
        return _refusal()  # вопрос о сущности, которой нет в базе знаний
    partials = []
    for community in kb.communities:
        if not community.summary:
            continue
        reply = llm.chat(
            [
                {"role": "system", "content": MAP_SYSTEM},
                {"role": "user", "content": f"Сводка:\n{community.summary}\n\nВопрос: {question}"},
            ],
            json_schema=MAP_SCHEMA,
            max_tokens=300,
        )
        parsed = _parse_partial(reply.content)
        # «В сводке не указано…» – не ответ, даже если модель поставила ему оценку выше нуля.
        if parsed and parsed[1] > 0 and parsed[0] and not _NON_ANSWER.match(parsed[0]):
            partials.append((parsed[1], parsed[0], community))
    if not partials:
        return _refusal()
    partials.sort(key=lambda item: -item[0])
    partials = partials[:MAX_PARTIALS]
    listed = "\n".join(f"{n}. (оценка {score}) {answer}" for n, (score, answer, _) in enumerate(partials, start=1))
    reply = llm.chat(
        [
            {"role": "system", "content": REDUCE_SYSTEM},
            {"role": "user", "content": f"Вопрос: {question}\n\nЧастичные ответы:\n{listed}\n\nИтоговый ответ:"},
        ],
        max_tokens=400,
    )
    text = reply.content.strip() or NOT_FOUND
    chunks = [chunk for _, _, c in partials for node in c.nodes for chunk in kb.graph.nodes[node].get("sources", [])]
    return Answer(text, sources=_docs(chunks), refused="не найдено" in text.lower())
