"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json
import re

from assistant.graphrag.textmatch import mentioned
from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

# Ответ на руководство по модели – это три-четыре десятка связей, 1024 токенов по умолчанию не хватает.
MAX_TOKENS = 4096

EXAMPLE_TEXT = """# Руководство по эксплуатации: моноблок BZ-999

Моноблок BZ-999 входит в линейку «Бриз».

- компрессор – деталь P-9901, поставщик «КомпрессорМаш»
- E-91 – перегрев, отказ узла «компрессор»

Регламент SP-199 применяется при ошибке E-91.
Деталь P-9901 снята с производства. Вместо неё устанавливается деталь P-9901B."""

EXAMPLE_ANSWER = {
    "entities": [],
    "relations": [
        {"subject_type": "Model", "subject": "BZ-999", "type": "BELONGS_TO", "object_type": "ProductLine",
         "object": "Бриз"},
        {"subject_type": "Model", "subject": "BZ-999", "type": "HAS_PART", "object_type": "Part", "object": "P-9901"},
        {"subject_type": "Part", "subject": "P-9901", "type": "IS_A", "object_type": "Component",
         "object": "компрессор"},
        {"subject_type": "Part", "subject": "P-9901", "type": "SUPPLIED_BY", "object_type": "Supplier",
         "object": "КомпрессорМаш"},
        {"subject_type": "ErrorCode", "subject": "E-91", "type": "INDICATES", "object_type": "Component",
         "object": "компрессор"},
        {"subject_type": "ErrorCode", "subject": "E-91", "type": "FIXED_BY", "object_type": "Procedure",
         "object": "SP-199"},
        {"subject_type": "Part", "subject": "P-9901", "type": "REPLACED_BY", "object_type": "Part",
         "object": "P-9901B"},
    ],
}

RELATION_HELP = """\
- BELONGS_TO: Model -> ProductLine. Модель входит в линейку.
- HAS_PART: Model -> Part. В модели установлена деталь (раздел «Состав узлов»).
- IS_A: Part -> Component. Деталь является узлом этого вида.
- SUPPLIED_BY: Part -> Supplier. Деталь поставляет поставщик.
- INDICATES: ErrorCode -> Component. Ошибка указывает на отказ узла.
- FIXED_BY: ErrorCode -> Procedure. Ошибка устраняется по регламенту.
- REPLACED_BY: Part -> Part. Старая деталь снята с производства и заменена новой. Только если это сказано прямо.
- FAILED: Model -> Component. Только в отчёте о выезде: модель из строки «Оборудование», узел из строки \
«Диагностика показала отказ узла»."""

# Связи, которые допустимы только в тексте определённого вида. Проверка выполняется кодом.
_REPORT = re.compile(r"Отч[её]т о выезде")
_DISCONTINUED = re.compile(r"(?<!не )снята с производства", re.IGNORECASE)


def _system_prompt(vocab: dict[str, list[str]]) -> str:
    names = "\n".join(f"- {kind}: {', '.join(values)}" for kind, values in vocab.items())
    example = json.dumps(EXAMPLE_ANSWER, ensure_ascii=False)
    return (
        "Ты извлекаешь граф знаний из документов сервисной службы «ПолярТех». Верни JSON с полями entities "
        "и relations. Бери только то, что прямо сказано в тексте фрагмента. Главное – связи: концы связей "
        "попадают в сущности автоматически, поэтому в entities перечисляй только сущности, которые не вошли "
        "ни в одну связь (обычно список пуст).\n\n"
        f"Типы сущностей: {', '.join(ENTITY_TYPES)}.\n"
        "Коды пиши латиницей через дефис: модель AR-210, деталь P-1042 или P-1042B, ошибка E-17, регламент SP-104. "
        "Номера бюллетеней (SB-2025-03) и отчётов (R-2025-017) – не сущности.\n"
        "Названия линеек, узлов и поставщиков пиши ровно как в списке, без кавычек и «ООО»:\n"
        f"{names}\n\n"
        "Связи и их направление (начало -> конец):\n"
        f"{RELATION_HELP}\n\n"
        "Каждая строка раздела «Состав узлов» вида «узел – деталь P-1010, поставщик «КомпрессорМаш»» даёт три "
        "связи: модель HAS_PART деталь, деталь IS_A узел, деталь SUPPLIED_BY поставщик. Не пропускай HAS_PART. "
        "Каждая строка раздела «Коды ошибок» даёт связь ошибка INDICATES узел.\n\n"
        "Пример.\nТекст:\n"
        f"{EXAMPLE_TEXT}\n"
        f"Ответ:\n{example}"
    )


def _parse(content: str) -> dict | None:
    """Разбирает ответ модели. None, если он не подходит под схему верхнего уровня."""
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if not isinstance(data.get("entities"), list) or not isinstance(data.get("relations"), list):
        return None
    return data


def _entity(raw_type, raw_name, chunk_codes: set[str], text: str, vocab: dict[str, list[str]]) -> Entity | None:
    """Каноническая сущность, подтверждённая текстом чанка, или None."""
    if not isinstance(raw_type, str) or not isinstance(raw_name, str) or not raw_name.strip():
        return None
    code = normalize_code(raw_name)
    if code:
        # Тип кода однозначно задаётся его префиксом, поэтому ошибку модели в типе можно исправить.
        return Entity(code_type(code), code) if code in chunk_codes else None
    # Названия ищутся по словарю: сначала в заявленном типе, затем в остальных словарных типах.
    kinds = ([raw_type] if raw_type not in CODE_TYPES else []) + [kind for kind in vocab if kind != raw_type]
    for kind in kinds:
        name = canonical_name(kind, raw_name, vocab)
        if name and mentioned(name, text):
            return Entity(kind, name)
    return None


def _discontinued(text: str) -> set[str]:
    """Коды деталей, о которых прямо сказано «снята с производства»: последний код перед этими словами в предложении."""
    codes = set()
    for match in _DISCONTINUED.finditer(text):
        found = find_codes(re.split(r"[.!?\n]", text[: match.start()])[-1])
        if found:
            codes.add(found[-1])
    return codes


SELF_LOOP_HINT = (
    "Связь соединяет две разные сущности: начало и конец не могут совпадать. Например, старая деталь REPLACED_BY "
    "новая деталь; модель из строки «Оборудование» FAILED узел из строки «Диагностика показала отказ узла»."
)


def _merge(first: ExtractionResult, second: ExtractionResult) -> ExtractionResult:
    entities = {e.node_id: e for e in [*first.entities, *second.entities]}
    relations = {(r.subject.node_id, r.type, r.object.node_id): r for r in [*first.relations, *second.relations]}
    return ExtractionResult(
        first.chunk_id, first.doc_id, list(entities.values()), list(relations.values()), first.dropped + second.dropped
    )


def _self_loops(data: dict) -> int:
    """Число связей, у которых модель поставила одну и ту же сущность в начало и в конец."""
    return sum(1 for item in data["relations"] if isinstance(item, dict) and item.get("subject") == item.get("object"))


def _allowed(relation: Relation, text: str) -> bool:
    if relation.type == "FAILED":
        return bool(_REPORT.search(text))
    if relation.type == "REPLACED_BY":
        return bool(_DISCONTINUED.search(text)) and relation.subject != relation.object
    return True


def _validate(data: dict, chunk: Chunk, vocab: dict[str, list[str]]) -> ExtractionResult:
    chunk_codes = set(find_codes(chunk.text))
    entities: dict[str, Entity] = {}
    relations: dict[tuple, Relation] = {}
    dropped = 0
    for item in data["entities"]:
        entity = _entity(item.get("type"), item.get("name"), chunk_codes, chunk.text, vocab) if isinstance(
            item, dict
        ) else None
        if entity is None:
            dropped += 1
        else:
            entities[entity.node_id] = entity
    for item in data["relations"]:
        relation = None
        if isinstance(item, dict) and item.get("type") in RELATION_SIGNATURES:
            subject = _entity(item.get("subject_type"), item.get("subject"), chunk_codes, chunk.text, vocab)
            obj = _entity(item.get("object_type"), item.get("object"), chunk_codes, chunk.text, vocab)
            if subject and obj:
                relation = Relation(subject, item["type"], obj)
                if not relation.matches_schema():
                    # Перепутанное направление чинится, если типы концов однозначно его задают.
                    swapped = Relation(obj, item["type"], subject)
                    relation = swapped if swapped.matches_schema() else None
                elif relation.type == "REPLACED_BY":
                    # Типы концов одинаковы, поэтому направление замены задаёт текст: снятая деталь – начало.
                    old = _discontinued(chunk.text)
                    if obj.name in old and subject.name not in old:
                        relation = Relation(obj, "REPLACED_BY", subject)
        if relation is None or not _allowed(relation, chunk.text):
            dropped += 1
            continue
        relations[(relation.subject.node_id, relation.type, relation.object.node_id)] = relation
        for end in (relation.subject, relation.object):
            entities.setdefault(end.node_id, end)
    return ExtractionResult(chunk.chunk_id, chunk.doc_id, list(entities.values()), list(relations.values()), dropped)


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    vocab = vocabulary()
    messages = [
        {"role": "system", "content": _system_prompt(vocab)},
        {"role": "user", "content": f"Текст:\n{chunk.text}\nОтвет:"},
    ]
    first: ExtractionResult | None = None
    for attempt in range(2):
        reply = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=MAX_TOKENS)
        data = _parse(reply.content)
        if data is not None:
            result = _validate(data, chunk, vocab)
            if first is not None:
                return _merge(first, result)
            if attempt == 1 or not _self_loops(data):
                return result
            # Модель замкнула связь на одну сущность, и эта связь отброшена: так теряются, например, замены
            # в бюллетенях. Свой ответ в контексте модель повторяет дословно, поэтому повтор – исходный запрос
            # с подсказкой, без её ответа. Подтверждённые кодом связи обеих попыток объединяются.
            first = result
            messages = [messages[0], {"role": "user", "content": f"Текст:\n{chunk.text}\n{SELF_LOOP_HINT}\nОтвет:"}]
        elif attempt == 0:
            # Повтор с пояснением: тот же самый запрос вернул бы из кеша тот же ответ.
            messages = [
                *messages,
                {"role": "assistant", "content": reply.content},
                {
                    "role": "user",
                    "content": "Ответ не разобран: нужен один JSON-объект с массивами entities и relations. "
                    "Повтори ответ строго по схеме.",
                },
            ]
    if first is not None:
        return first
    return ExtractionResult(chunk.chunk_id, chunk.doc_id)
