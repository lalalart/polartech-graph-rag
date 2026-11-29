"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import code_type, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]


def _function(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_PART = {"type": "string", "description": "Номер детали, например P-1042 или P-1042B"}
_WAREHOUSE = {"type": "string", "enum": WAREHOUSES, "description": "Склад"}
_QUESTION = {"type": "string", "description": "Вопрос своими словами, с кодами моделей, ошибок и деталей"}

# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
TOOL_SCHEMAS: list[dict] = [
    _function(
        "search_knowledge",
        "Факты из базы знаний о конкретных моделях, ошибках, узлах и деталях: на какой узел указывает ошибка, "
        "какая деталь стоит в модели, чем заменена снятая с производства деталь, кто поставщик, какой регламент. "
        "Вызывай первым, если номер детали ещё неизвестен.",
        {"question": _QUESTION},
        ["question"],
    ),
    _function(
        "summarize_topic",
        "Обзор по всему корпусу документов: какой узел чаще всего отказывает, у какой модели больше отказов, "
        "какие детали сняты с производства в линейке.",
        {"question": _QUESTION},
        ["question"],
    ),
    _function(
        "check_stock",
        "Остаток детали на складе по данным ERP и признак discontinued (снята с производства).",
        {"part_id": _PART, "warehouse": _WAREHOUSE},
        ["part_id", "warehouse"],
    ),
    _function(
        "get_price",
        "Цена детали в рублях по данным ERP и признак discontinued (снята с производства).",
        {"part_id": _PART},
        ["part_id"],
    ),
    _function(
        "create_service_order",
        "Заказ детали на склад для ремонта модели. Только если пользователь просит оформить заказ и назвал "
        "количество. Заказ создаётся после подтверждения человека.",
        {
            "part_id": _PART,
            "warehouse": _WAREHOUSE,
            "qty": {"type": "integer", "minimum": 1, "description": "Количество, названное пользователем"},
            "model": {"type": "string", "description": "Код модели оборудования, например AR-210"},
        },
        ["part_id", "warehouse", "qty", "model"],
    ),
]


class ToolArgumentError(ValueError):
    """Аргумент не прошёл проверку."""


def canonical_part(value) -> str:
    code = normalize_code(value) if isinstance(value, str) else None
    if not code or code_type(code) != "Part":
        raise ToolArgumentError(f"номер детали должен иметь вид P-1042 или P-1042B, получено: {value!r}")
    return code


def canonical_model(value) -> str:
    code = normalize_code(value) if isinstance(value, str) else None
    if not code or code_type(code) != "Model":
        raise ToolArgumentError(f"код модели должен иметь вид AR-210, получено: {value!r}")
    return code


def canonical_warehouse(value) -> str:
    """Склад из списка. Принимает и косвенный падеж: «Казани» -> «Казань»."""
    if isinstance(value, str):
        lowered = value.strip().lower()
        for warehouse in WAREHOUSES:
            if lowered == warehouse.lower() or (lowered.startswith(warehouse.lower()[:-1]) and len(lowered) > 3):
                return warehouse
    raise ToolArgumentError(f"склад должен быть одним из: {', '.join(WAREHOUSES)}; получено: {value!r}")


def canonical_qty(value) -> int:
    if isinstance(value, bool):
        raise ToolArgumentError("количество должно быть целым числом больше нуля")
    try:
        qty = int(value)
    except (TypeError, ValueError):
        raise ToolArgumentError(f"количество должно быть целым числом больше нуля, получено: {value!r}") from None
    if qty != value and str(qty) != str(value).strip():
        raise ToolArgumentError(f"количество должно быть целым числом, получено: {value!r}")
    if qty <= 0:
        raise ToolArgumentError(f"количество должно быть больше нуля, получено: {value!r}")
    return qty


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """

    def guarded(action: Callable[[], dict]) -> dict:
        try:
            return action()
        except ToolArgumentError as exc:
            return {"error": f"неверный аргумент: {exc}"}
        except ErpNotFound as exc:
            return {"error": f"данных нет: ERP не знает такой детали ({exc})"}
        except ErpRejected as exc:
            return {"error": f"ERP отклонила запрос: {exc}"}

    def search_knowledge(question: str) -> dict:
        def run() -> dict:
            if not isinstance(question, str) or not question.strip():
                raise ToolArgumentError("нужен текст вопроса")
            answer = local_search(question, kb, llm)
            return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

        return guarded(run)

    def summarize_topic(question: str) -> dict:
        def run() -> dict:
            if not isinstance(question, str) or not question.strip():
                raise ToolArgumentError("нужен текст вопроса")
            answer = global_search(question, kb, llm)
            return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

        return guarded(run)

    def check_stock(part_id: str, warehouse: str) -> dict:
        return guarded(lambda: erp.get_stock(canonical_part(part_id), canonical_warehouse(warehouse)))

    def get_price(part_id: str) -> dict:
        return guarded(lambda: erp.get_price(canonical_part(part_id)))

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        def run() -> dict:
            args = (canonical_part(part_id), canonical_warehouse(warehouse), canonical_qty(qty), canonical_model(model))
            return erp.create_order(*args)

        return guarded(run)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
