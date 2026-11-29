"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import (
    TOOL_SCHEMAS,
    ToolArgumentError,
    canonical_model,
    canonical_part,
    canonical_qty,
    canonical_warehouse,
)
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes
from assistant.infra.llm import LLMClient, ToolCall, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

NOT_FOUND = "В базе знаний не найдено."
ERP_ATTEMPTS = 3
ERP_FAILED = "Данные ERP получить не удалось."
KNOWLEDGE_TOOLS = ("search_knowledge", "summarize_topic")
ERP_TOOLS = ("check_stock", "get_price", "create_service_order")

SYSTEM = (
    "Ты ассистент диспетчера сервисной службы «ПолярТех»: витрины «Арктика», моноблоки «Бриз», чиллеры "
    "«Гольфстрим». Отвечай по-русски, кратко и только по результатам инструментов.\n"
    "Порядок работы:\n"
    "1. Если номер детали не назван в вопросе, сначала вызови search_knowledge: он скажет, какой узел отказал, "
    "какая деталь стоит в модели и чем она заменена. Обзорные вопросы по всему корпусу – summarize_topic.\n"
    "2. Если деталь снята с производства, работай с последней деталью цепочки замен.\n"
    "3. Остаток проверяй через check_stock, цену – через get_price. Номера деталей бери только из вопроса "
    "или из ответов инструментов.\n"
    "4. create_service_order вызывай, только если пользователь просит оформить заказ. Количество бери из вопроса.\n"
    "5. Не придумывай цены, остатки и номера. Если инструменты не нашли данных, ответь: «В базе знаний не найдено.»\n"
    "В ответе назови деталь, а если о них спрашивали – остаток (шт.) и цену (руб.)."
)

NO_TOOLS_NOTE = (
    "Ты не вызвал ни одного инструмента, а отвечать можно только по их результатам. Вызови search_knowledge "
    "(обзорный вопрос – summarize_topic, остаток – check_stock, цена – get_price)."
)

_NUMBER = r"(?<![\w-])(?:\d{1,3}(?:[   ]\d{3})+|\d+)(?![\w-])"
_WITH_UNIT = re.compile(rf"({_NUMBER})\s*(руб|₽|шт)")
_WORDS = {
    "один": 1, "одну": 1, "одна": 1, "одной": 1, "два": 2, "две": 2, "двух": 2, "три": 3, "трёх": 3, "трех": 3,
    "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
}  # fmt: skip


def _digits(raw: str) -> str:
    return re.sub(r"\D", "", raw)


def _named_quantities(question: str) -> set[int]:
    """Количества, которые назвал пользователь: числа вне кодов и числительные словами."""
    code_digits = {_digits(code) for code in find_codes(question)}
    numbers = {int(_digits(raw)) for raw in re.findall(_NUMBER, question) if _digits(raw) not in code_digits}
    words = {_WORDS[w] for w in re.findall(r"[а-яё]+", question.lower()) if w in _WORDS}
    return numbers | words


def _normalize(name: str, args: dict) -> dict:
    """Аргументы в каноническом виде. Нераспознанное значение остаётся как есть: его отклонит инструмент."""
    convert = {"part_id": canonical_part, "warehouse": canonical_warehouse, "qty": canonical_qty}
    if name == "create_service_order":
        convert["model"] = canonical_model
    normalized = {}
    for key, value in args.items():
        try:
            normalized[key] = convert[key](value) if key in convert else value
        except ToolArgumentError:
            normalized[key] = value
    return normalized


def _ungrounded(answer: str, question: str, observed: str) -> list[str]:
    """Коды, цены и остатки из ответа, которых нет ни в вопросе, ни в результатах инструментов."""
    known_codes = set(find_codes(question)) | set(find_codes(observed))
    known_numbers = set(re.findall(r"\d+", observed)) | {_digits(n) for n in re.findall(_NUMBER, question)}
    problems = [code for code in find_codes(answer) if code not in known_codes]
    for raw, unit in _WITH_UNIT.findall(answer):
        if _digits(raw) not in known_numbers:
            problems.append(f"{_digits(raw)} {unit}")
    return problems


class _Session:
    """Состояние одного диалога: история, шаги, результаты инструментов."""

    def __init__(self, question: str, tools: dict[str, Callable[..., dict]], confirm: bool) -> None:
        self.question = question
        self.tools = tools
        self.confirm = confirm
        self.steps: list[ToolStep] = []
        self.results: dict[str, tuple[dict, str | None]] = {}  # ключ вызова -> (результат, ошибка)
        self.sources: list[str] = []
        self.pending: dict | None = None
        self.clarification: str | None = None
        self.erp_failed = False

    def observed(self) -> str:
        return json.dumps([step.result for step in self.steps if step.result is not None], ensure_ascii=False)

    def known_codes(self) -> set[str]:
        return set(find_codes(self.question)) | set(find_codes(self.observed()))

    def record(self, name: str, args: dict, result: dict | None, error: str | None) -> dict:
        self.steps.append(ToolStep(name, args, result, error))
        if error and result is None:
            return {"error": error}
        return result or {}

    def run(self, call: ToolCall) -> dict:
        """Выполняет один вызов модели и возвращает то, что увидит модель."""
        name, raw = call.name, call.arguments
        if name not in self.tools:
            return self.record(name, raw, None, f"неизвестный инструмент {name}; доступны: {', '.join(self.tools)}")
        if not isinstance(raw, dict) or "_raw" in raw:
            return self.record(name, raw if isinstance(raw, dict) else {}, None, "аргументы не разобраны как JSON")
        args = _normalize(name, raw)
        key = json.dumps([name, args], ensure_ascii=False, sort_keys=True)
        if key in self.results:
            result, error = self.results[key]
            return self.record(name, args, result, error)  # повтор: прежний результат без нового вызова
        part = args.get("part_id")
        if name in ERP_TOOLS and isinstance(part, str) and part not in self.known_codes():
            error = (
                f"номер детали {part} не встречался ни в вопросе, ни в результатах инструментов. "
                "Сначала узнайте номер через search_knowledge."
            )
            return self.record(name, args, None, error)
        if name == "create_service_order":
            stop = self._order_checks(args)
            if stop is not None:
                return stop
        result, error = self._execute(name, args)
        self.results[key] = (result, error)
        if result is not None and name in KNOWLEDGE_TOOLS:
            self.sources += [s for s in result.get("sources", []) if s not in self.sources]
        return self.record(name, args, result, error)

    def _order_checks(self, args: dict) -> dict | None:
        qty = args.get("qty")
        if not isinstance(qty, int) or qty not in _named_quantities(self.question):
            self.clarification = f"Сколько штук детали {args.get('part_id', '')} заказать? Назовите количество."
            return self.record("create_service_order", args, None, "количество не названо пользователем")
        if not self.confirm:
            # Заказ с последствиями: без подтверждения человека не выполняется (FR-9).
            self.pending = {"tool": "create_service_order", "args": args}
            result = {"status": "ожидает подтверждения", **args}
            return self.record("create_service_order", args, result, "заказ ожидает подтверждения человека")
        return None

    def _execute(self, name: str, args: dict) -> tuple[dict | None, str | None]:
        last: Exception | None = None
        for _ in range(ERP_ATTEMPTS):
            try:
                result = self.tools[name](**args)
            except ErpUnavailable as exc:
                last = exc
                continue
            except TypeError as exc:
                return None, f"неверный набор аргументов: {exc}"
            if not isinstance(result, dict):
                return None, "инструмент вернул не словарь"
            return result, result.get("error")
        self.erp_failed = True
        return None, f"ERP недоступна после {ERP_ATTEMPTS} попыток ({last}). {ERP_FAILED}"


def _answer_of(llm: LLMClient, messages: list[dict], tools: list[dict] | None) -> tuple[str, list[ToolCall]]:
    reply = llm.chat(messages, tools=tools, max_tokens=600)
    return reply.content.strip(), reply.tool_calls


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    session = _Session(question, tools, confirm)
    messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    interrupted = False
    nudged = reminded = corrected = checked = False
    answer = ""
    while True:
        reply = llm.chat(messages, tools=TOOL_SCHEMAS, max_tokens=600)
        if not reply.tool_calls and not session.steps and not nudged:
            # Ответ без единого инструмента ничем не подтверждён: модель отвечала «не найдено»,
            # не заглянув в базу знаний. Один раз возвращаем её к инструментам.
            nudged = True
            messages += [{"role": "assistant", "content": reply.content}, {"role": "user", "content": NO_TOOLS_NOTE}]
            continue
        missing = _missing_tools(question, session) if not reply.tool_calls and not reminded else []
        if missing:
            # В вопросе спрашивают цену или остаток, а нужный инструмент ни разу не вызывался.
            reminded = True
            note = f"В вопросе спрашивают то, что знает только ERP. Вызови {' и '.join(missing)}, потом ответь."
            messages += [{"role": "assistant", "content": reply.content}, {"role": "user", "content": note}]
            continue
        if not reply.tool_calls:
            answer = reply.content.strip()
            problems = _ungrounded(answer, question, session.observed())
            if problems and not corrected:
                # Сверка ответа (FR-10) внутри цикла: исправляя ответ, модель может вызвать инструмент,
                # который пропустила, например check_stock вместо выдуманного остатка.
                corrected = True
                messages += [
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content": _fix_note(problems, session)},
                ]
                continue
            answer = NOT_FOUND if problems else answer
            checked = True
            break
        messages.append(reply.as_message())
        for call in reply.tool_calls:
            if len(session.steps) >= max_steps:
                interrupted = True
                messages.append(tool_message(call, {"error": "лимит вызовов инструментов исчерпан"}))
                continue
            messages.append(tool_message(call, session.run(call)))
            if session.clarification:
                return AgentResult(session.clarification, session.steps, session.sources)
        if interrupted or session.pending:
            note = (
                "Лимит вызовов инструментов исчерпан. Ответь по уже полученным данным, без новых вызовов."
                if interrupted
                else "Заказ передан человеку на подтверждение. Кратко ответь пользователю по полученным данным "
                "и напиши, что заказ ждёт подтверждения."
            )
            answer, _ = _answer_of(llm, [*messages, {"role": "user", "content": note}], None)
            break
        if len(session.steps) >= max_steps:
            interrupted = True
            note = "Лимит вызовов инструментов исчерпан. Ответь по полученным данным."
            answer, _ = _answer_of(llm, [*messages, {"role": "user", "content": note}], None)
            break

    if not checked:
        answer = _checked_answer(answer, question, session, llm, messages)
    refused = answer == NOT_FOUND or _is_refusal(answer, session)
    if interrupted:
        answer = f"Работа прервана: исчерпан лимит в {max_steps} вызовов инструментов. {answer}".strip()
    if session.erp_failed and "ERP" not in answer:
        answer = f"{answer} {ERP_FAILED}".strip()
    for step in session.steps:
        order_id = (step.result or {}).get("order_id") if step.tool == "create_service_order" else None
        if order_id and step.error is None and order_id not in answer:
            answer = f"{answer} Номер заказа: {order_id}.".strip()
    return AgentResult(
        answer=answer or NOT_FOUND,
        steps=session.steps,
        sources=session.sources,
        refused=refused,
        needs_confirmation=session.pending is not None,
        pending_action=session.pending,
    )


_ASKS_PRICE = re.compile(r"сколько\s+стоит|цен[аыуе]|стоимост", re.IGNORECASE)
_ASKS_STOCK = re.compile(r"на\s+склад|остат|сколько\s+штук|в\s+наличии", re.IGNORECASE)
_ASKS_ORDER = re.compile(r"оформи(?:ть)?\s+заказ|\bзакажи\b|создай\s+заказ", re.IGNORECASE)


def _missing_tools(question: str, session: _Session) -> list[str]:
    """ERP-инструменты, о которых просит вопрос, но которые модель ни разу не вызывала.

    Без этого модель отвечала «заказ оформлен», не вызвав create_service_order.
    """
    tried = {step.tool for step in session.steps}
    missing = []
    if _ASKS_STOCK.search(question) and "check_stock" not in tried:
        missing.append("check_stock")
    if _ASKS_PRICE.search(question) and "get_price" not in tried:
        missing.append("get_price")
    if _ASKS_ORDER.search(question) and "create_service_order" not in tried:
        missing.append("create_service_order")
    return missing


def _fix_note(problems: list[str], session: _Session) -> str:
    called = {step.tool for step in session.steps if step.error is None}
    note = (
        f"В ответе есть данные, которых нет ни в вопросе, ни в результатах инструментов: {', '.join(problems)}. "
        "Исправь ответ: используй только полученные данные, ничего не добавляй."
    )
    if any(p.endswith("шт") for p in problems) and "check_stock" not in called:
        note += " Остаток узнай через check_stock."
    if any(p.endswith("руб") or p.endswith("₽") for p in problems) and "get_price" not in called:
        note += " Цену узнай через get_price."
    return note


def _checked_answer(answer: str, question: str, session: _Session, llm: LLMClient, messages: list[dict]) -> str:
    """Сверка ответа с вопросом и результатами инструментов (FR-10): одна попытка исправить, потом отказ."""
    problems = _ungrounded(answer, question, session.observed())
    if not problems:
        return answer
    note = _fix_note(problems, session)
    retry = [*messages, {"role": "assistant", "content": answer}, {"role": "user", "content": note}]
    corrected, _ = _answer_of(llm, retry, None)
    if corrected and not _ungrounded(corrected, question, session.observed()):
        return corrected
    return NOT_FOUND


def _is_refusal(answer: str, session: _Session) -> bool:
    lowered = answer.lower()
    if "в базе знаний не найдено" in lowered:
        return True
    succeeded = [s for s in session.steps if s.error is None and s.result and not s.result.get("refused")]
    return not succeeded and ("не найден" in lowered or "нет данных" in lowered)
