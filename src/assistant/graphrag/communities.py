"""Сообщества графа и их сводки. Требование FR-3."""

import re
from collections import Counter, defaultdict

import networkx as nx

from assistant.graphrag.textmatch import mentioned
from assistant.infra.config import vocabulary
from assistant.infra.grounding import find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community

SEED = 42
MAX_WORDS = 150
MAX_SHEET_CHARS = 3000

TYPE_TITLES = {
    "ProductLine": "линейки",
    "Model": "модели",
    "Component": "узлы",
    "Part": "детали",
    "ErrorCode": "коды ошибок",
    "Procedure": "регламенты",
    "Supplier": "поставщики",
}

SUMMARY_SYSTEM = (
    "Ты пишешь сводку фрагмента графа знаний сервисной службы «ПолярТех»: витрины «Арктика», моноблоки «Бриз», "
    "чиллеры «Гольфстрим». Пиши связный текст по-русски, не длиннее 120 слов. Используй только факты и числа "
    "из списка, не пересчитывай их и не придумывай новых. Коды пиши точно. Если в списке есть строки «Линейка …», "
    "начни с них: какой узел чаще всего отказывает в линейке и у какой модели больше всего отказов. Если таких "
    "строк нет, не пиши «чаще всего» и «больше всего», а перечисли отказы из отчётов с числами. О деталях, снятых "
    "с производства, пиши только по строке «Замены»."
)


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph.nodes))
    for source, target, data in sorted(graph.edges(data=True)):
        weight = data.get("weight", 1)
        if undirected.has_edge(source, target):
            undirected[source][target]["weight"] += weight
        else:
            undirected.add_edge(source, target, weight=weight)
    parts = nx.community.louvain_communities(undirected, weight="weight", seed=SEED)
    ordered = sorted((sorted(part) for part in parts), key=lambda nodes: (-len(nodes), nodes[0]))
    return [Community(number, nodes) for number, nodes in enumerate(ordered)]


def _name(graph: nx.DiGraph, node: str) -> str:
    return graph.nodes[node]["name"]


def _edges_of_type(graph: nx.DiGraph, kind: str):
    return [(u, v, d) for u, v, d in graph.edges(data=True) if d["type"] == kind]


def _replacement_chain(graph: nx.DiGraph, part: str) -> list[str]:
    chain, current = [part], part
    while True:
        nxt = [v for _, v, d in graph.out_edges(current, data=True) if d["type"] == "REPLACED_BY" and v not in chain]
        if not nxt:
            return chain
        current = nxt[0]
        chain.append(current)


def _line_stats(graph: nx.DiGraph, line: str) -> list[str]:
    """Подсчёты по всей линейке: отказы по узлам и моделям, снятые с производства детали из руководств."""
    models = sorted(u for u, _, d in graph.in_edges(line, data=True) if d["type"] == "BELONGS_TO")
    by_component: Counter = Counter()
    by_model: Counter = Counter()
    replaced: dict[str, list[str]] = defaultdict(list)
    for model in models:
        for _, target, data in graph.out_edges(model, data=True):
            if data["type"] == "FAILED":
                by_component[_name(graph, target)] += data["weight"]
                by_model[_name(graph, model)] += data["weight"]
            elif data["type"] == "HAS_PART" and len(_replacement_chain(graph, target)) > 1:
                replaced[target].append(_name(graph, model))
    title = f"Линейка «{_name(graph, line)}» ({', '.join(_name(graph, m) for m in models)})"
    lines = []
    if by_component:
        top = ", ".join(f"{name} – {count}" for name, count in by_component.most_common())
        lines.append(f"{title}: отказы по узлам за все отчёты: {top}.")
        per_model = ", ".join(f"{name} – {count}" for name, count in by_model.most_common())
        lines.append(f"{title}: отказы по моделям: {per_model}.")
    if replaced:
        chains = "; ".join(
            f"{' -> '.join(_name(graph, p) for p in _replacement_chain(graph, part))} (в моделях {', '.join(models_)})"
            for part, models_ in sorted(replaced.items())
        )
        lines.append(f"{title}: в руководствах указаны детали, снятые с производства: {chains}.")
    return lines


def _fact_sheet(community: Community, graph: nx.DiGraph) -> str:
    """Факты и числа сообщества. Всё считается кодом по рёбрам графа и их весам."""
    members = set(community.nodes)
    lines: list[str] = []
    by_type: dict[str, list[str]] = defaultdict(list)
    for node in community.nodes:
        by_type[graph.nodes[node]["type"]].append(_name(graph, node))
    composition = "; ".join(
        f"{TYPE_TITLES.get(kind, kind)}: {', '.join(sorted(names))}" for kind, names in sorted(by_type.items())
    )
    lines.append(f"Состав фрагмента: {composition}.")

    lines_of_interest = {n for n in community.nodes if graph.nodes[n]["type"] == "ProductLine"}
    for node in community.nodes:
        if graph.nodes[node]["type"] == "Model":
            lines_of_interest |= {v for _, v, d in graph.out_edges(node, data=True) if d["type"] == "BELONGS_TO"}
    for line in sorted(lines_of_interest):
        lines += _line_stats(graph, line)

    failed = [(u, v, d["weight"]) for u, v, d in _edges_of_type(graph, "FAILED") if u in members or v in members]
    if failed:
        failed.sort(key=lambda item: (-item[2], item[0], item[1]))
        lines.append(
            "Отказы узлов этого фрагмента по отчётам, не рейтинг линейки (модель – узел – число отчётов): "
            + "; ".join(f"{_name(graph, u)} – {_name(graph, v)} – {w}" for u, v, w in failed[:25])
            + "."
        )

    chains = []
    for node in sorted(members):
        if graph.nodes[node]["type"] == "Part":
            chain = _replacement_chain(graph, node)
            has_predecessor = any(d["type"] == "REPLACED_BY" for _, _, d in graph.in_edges(node, data=True))
            if len(chain) > 1 and not has_predecessor:
                chains.append(" -> ".join(_name(graph, p) for p in chain))
    if chains:
        lines.append(f"Замены деталей, снятых с производства: {'; '.join(chains)}.")

    errors = []
    for node in sorted(members):
        if graph.nodes[node]["type"] == "ErrorCode":
            out = graph.out_edges(node, data=True)
            parts = [f"узел {_name(graph, v)}" for _, v, d in out if d["type"] == "INDICATES"]
            parts += [f"регламент {_name(graph, v)}" for _, v, d in out if d["type"] == "FIXED_BY"]
            if parts:
                errors.append(f"{_name(graph, node)}: {', '.join(parts)}")
    if errors:
        lines.append(f"Коды ошибок: {'; '.join(errors)}.")

    supplied: Counter = Counter()
    for u, v, _ in _edges_of_type(graph, "SUPPLIED_BY"):
        if u in members or v in members:
            supplied[_name(graph, v)] += 1
    if supplied:
        lines.append(
            "Поставщики (число деталей): " + ", ".join(f"{name} – {count}" for name, count in supplied.most_common())
        )
    sheet = "\n".join(f"- {line}" for line in lines)
    return sheet[:MAX_SHEET_CHARS]


_LINE_TOP = re.compile(r"Линейка «([^»]+)» \([^)]*\): отказы по (?:узлам за все отчёты|моделям): (.+?) – \d")
_RANKING = re.compile(r"чаще всего|больше всего|наибольш|наиболее част", re.IGNORECASE)
_REPLACED = re.compile(r"снят|замен", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w-])\d+(?![\w-])")


def _unsupported(summary: str, sheet: str) -> list[str]:
    """Утверждения сводки, которых нет в листе фактов, и пропущенные подсчёты. Пустой список – сводка годится."""
    problems = [f"код {code}" for code in sorted(set(find_codes(summary)) - set(find_codes(sheet)))]
    problems += [f"число {n}" for n in sorted(set(_NUMBER.findall(summary)) - set(_NUMBER.findall(sheet)))]
    if _REPLACED.search(summary) and "->" not in sheet:
        problems.append("замена, которой нет в фактах")
    tops: dict[str, set[str]] = defaultdict(set)
    for line, name in _LINE_TOP.findall(sheet):
        tops[line].add(name)
    # Полнота: подсчёты по линейке – главное для обзорных вопросов, их сводка терять не должна.
    for name in sorted(set().union(*tops.values())):
        if name not in summary and not mentioned(name, summary):
            problems.append(f"пропущено {name}")
    summary_codes = set(find_codes(summary))
    for listed in re.findall(r"снятые с производства: (.+)", sheet):
        for chain in listed.split(";"):
            old = find_codes(chain)[:1]
            if old and old[0] not in summary_codes:
                problems.append(f"пропущена снятая деталь {old[0]}")
    known_lines = vocabulary().get("ProductLine", [])
    for sentence in re.split(r"(?<=[.!?])\s+", summary):
        if not _RANKING.search(sentence):
            continue
        named = [line for line in known_lines if line in sentence] or list(tops)
        candidates = {name for line in named for name in tops.get(line, ())}
        if not any(name in sentence or mentioned(name, sentence) for name in candidates):
            problems.append(f"«чаще всего» без подсчёта: {sentence[:60]}")
    return problems


def _limit_words(text: str, limit: int = MAX_WORDS) -> str:
    words = text.split()
    return " ".join(words[:limit])


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    sheet = _fact_sheet(community, graph)
    reply = llm.chat(
        [
            {"role": "system", "content": SUMMARY_SYSTEM},
            {"role": "user", "content": f"Факты фрагмента {community.community_id}:\n{sheet}\n\nСводка:"},
        ],
        max_tokens=400,
    )
    summary = _limit_words(reply.content.strip())
    if summary and not _unsupported(summary, sheet):
        return summary
    # Сводка не подтверждена листом фактов: вместо неё сам лист, подсчёты впереди, состав фрагмента в конце.
    rows = sheet.split("\n")
    return _limit_words("\n".join(rows[1:] + rows[:1]))
