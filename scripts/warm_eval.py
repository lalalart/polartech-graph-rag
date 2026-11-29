"""Прогрев кеша оценки: вопросы выбранных режимов в несколько потоков.

Запуск: uv run python scripts/warm_eval.py baseline,local,global,agent. Потом make eval-all берёт ответы из кеша.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from assistant.infra.cli import Context, runner
from assistant.infra.config import Settings, make_erp
from assistant.infra.llm import LLMClient


def main() -> None:
    modes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["baseline", "local", "global", "agent"]
    settings = Settings.from_env()
    http = httpx.Client(
        base_url=settings.llm_base_url.rstrip("/"),
        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        timeout=7200,
    )
    llm = LLMClient(
        settings.llm_base_url,
        settings.llm_model,
        settings.embed_model,
        api_key=settings.llm_api_key,
        cache_dir=settings.artifacts_dir / "llm_cache",
        http=http,
    )
    context = Context(settings, llm, make_erp(settings))
    lines = Path("data/questions_dev.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    asks = {mode: runner(mode, context) for mode in modes}
    tasks = [(mode, question) for mode in modes for question in questions]
    start, done = time.time(), 0
    with ThreadPoolExecutor(4) as pool:
        futures = {pool.submit(asks[mode], q["question"]): (mode, q) for mode, q in tasks}
        for future in as_completed(futures):
            mode, question = futures[future]
            done += 1
            try:
                out = future.result()
            except Exception as exc:  # noqa: BLE001 – прогрев продолжается, ошибка видна в логе
                print(f"[{done}] {mode} {question['id']}: ОШИБКА {exc!r}", flush=True)
                continue
            print(
                f"[{done}/{len(tasks)} {time.time() - start:.0f}s] {mode} {question['id']}: "
                f"{out.text[:160]!r} refused={out.refused}",
                flush=True,
            )
    print("готово за", round(time.time() - start), "с", flush=True)


if __name__ == "__main__":
    main()
