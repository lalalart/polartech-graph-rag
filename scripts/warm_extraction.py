"""Прогрев кеша извлечения: все чанки в несколько потоков.

Запуск: uv run python scripts/warm_extraction.py 4. Потом make index берёт ответы из кеша.
У клиента большой таймаут: на процессоре длинное руководство в четыре потока читается дольше 10 минут.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from assistant.graphrag.extraction import extract_chunk
from assistant.infra.chunking import load_chunks
from assistant.infra.config import Settings
from assistant.infra.llm import LLMClient


def main() -> None:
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
    chunks = load_chunks(settings.data_dir / "corpus")
    # Длинные руководства первыми, чтобы в конце не ждать одного долгого запроса.
    order = sorted(chunks, key=lambda c: (not c.doc_id.startswith("manual"), -len(c.text)))
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    start, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(extract_chunk, chunk, llm): chunk for chunk in order}
        for future in as_completed(futures):
            chunk = futures[future]
            done += 1
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 – прогрев продолжается, ошибка видна в логе
                print(f"[{done}] {chunk.chunk_id}: ОШИБКА {exc!r}", flush=True)
                continue
            relations = "; ".join(f"{r.subject.name} {r.type} {r.object.name}" for r in result.relations)
            print(
                f"[{done}/{len(chunks)} {time.time() - start:.0f}s] {chunk.chunk_id}: ent {len(result.entities)} "
                f"rel {len(result.relations)} dropped {result.dropped} :: {relations}",
                flush=True,
            )
    print("готово за", round(time.time() - start), "с", flush=True)


if __name__ == "__main__":
    main()
