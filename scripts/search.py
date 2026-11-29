#!/usr/bin/env python3
"""search.py — семантический поиск по коллекции documents в Qdrant.

Пример вызова (Python 3.12 запускается лаунчером py, а не заглушкой python):

    py scripts/search.py "как оформить возмещение расходов"
    py scripts/search.py "сроки согласования договора"
    py scripts/search.py "报销流程"

Что делает:
    1. Кодирует запрос моделью sentence-transformers/all-MiniLM-L6-v2
       с normalize_embeddings=True — так же, как scripts/ingest.py.
    2. Ищет TOP_K ближайших чанков через client.query_points()
       (новый API; client.search() устарел).
    3. Печатает rank, score (3 знака), source, page, chunk_index
       и первые 150 символов text.
    4. Если в запросе есть "возмещ" / "расход" / "报销", добавляет +0.05
       к score чанков из expense_reimbursement.pdf (имитация гибридного
       поиска) и помечает такие результаты звёздочкой.
    5. Понятно сообщает, если коллекция пуста или Qdrant недоступен.

Переменная окружения:
    QDRANT_URL — адрес Qdrant, по умолчанию http://localhost:6333.
"""

from __future__ import annotations

import os
import sys

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "documents"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 3
# Кандидатов берём с запасом, чтобы буст мог поднять чанк в топ-3.
CANDIDATE_LIMIT = 10

BOOST_KEYWORDS = ("возмещ", "расход", "报销")
BOOST_SOURCE = "expense_reimbursement.pdf"
BOOST_VALUE = 0.05
BOOST_MARK = "*"

PREVIEW_CHARS = 150


def load_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, timeout=5.0)


def encode_query(model: SentenceTransformer, query: str) -> list[float]:
    vector = model.encode(query, normalize_embeddings=True,
                          show_progress_bar=False)
    return vector.tolist()


def query_points(client: QdrantClient, vector: list[float],
                 limit: int = CANDIDATE_LIMIT):
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )
    return response.points


def boost_keywords(query: str) -> list[str]:
    lowered = query.lower()
    return [word for word in BOOST_KEYWORDS if word in lowered]


def rank_results(points, keywords: list[str]) -> list[dict]:
    """Сортирует кандидатов по score с учётом keyword-буста."""
    ranked = []
    for position, point in enumerate(points):
        payload = point.payload or {}
        score = float(point.score)
        boosted = bool(keywords) and str(payload.get("source", "")) == BOOST_SOURCE
        if boosted:
            score += BOOST_VALUE
        ranked.append({
            "score": score,
            "position": position,
            "boosted": boosted,
            "payload": payload,
        })
    ranked.sort(key=lambda item: (-item["score"], item["position"]))
    return ranked[:TOP_K]


def preview(text) -> str:
    flat = " ".join(str(text).split())
    if not flat:
        return "(текст отсутствует)"
    if len(flat) > PREVIEW_CHARS:
        return flat[:PREVIEW_CHARS].rstrip() + "…"
    return flat


def main() -> int:
    if len(sys.argv) < 2:
        print('Использование: py scripts/search.py "текст запроса"',
              file=sys.stderr)
        return 2

    query = " ".join(sys.argv[1:]).strip()
    if not query:
        print("Пустой запрос: передайте текст запроса.", file=sys.stderr)
        return 2

    print(f"Запрос: {query}")

    # --- подключение и проверка коллекции -------------------------------
    try:
        client = load_client()
        if not client.collection_exists(COLLECTION_NAME):
            print(f"Коллекция '{COLLECTION_NAME}' не найдена в Qdrant "
                  f"({QDRANT_URL}).", file=sys.stderr)
            print("Загрузите документы: py scripts/ingest.py", file=sys.stderr)
            return 1
        total = client.count(collection_name=COLLECTION_NAME, exact=True).count
    except Exception as exc:
        print(f"Не удалось подключиться к Qdrant ({QDRANT_URL}): {exc}",
              file=sys.stderr)
        print("Проверьте, что контейнер запущен: docker compose up -d",
              file=sys.stderr)
        return 1

    if total == 0:
        print(f"Коллекция '{COLLECTION_NAME}' пуста — искать нечего.",
              file=sys.stderr)
        print("Загрузите документы: py scripts/ingest.py", file=sys.stderr)
        return 1

    # --- эмбеддинг запроса и поиск --------------------------------------
    try:
        model = SentenceTransformer(MODEL_NAME)
        vector = encode_query(model, query)
    except Exception as exc:
        print(f"Не удалось закодировать запрос моделью {MODEL_NAME}: {exc}",
              file=sys.stderr)
        return 1

    try:
        points = query_points(client, vector)
    except AttributeError:
        print("Установленный qdrant-client не поддерживает query_points().",
              file=sys.stderr)
        print("Обновите пакет: py -m pip install -U qdrant-client",
              file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Ошибка поиска в Qdrant: {exc}", file=sys.stderr)
        return 1

    if not points:
        print("По запросу ничего не найдено.", file=sys.stderr)
        return 1

    keywords = boost_keywords(query)
    hits = rank_results(points, keywords)

    # --- вывод ----------------------------------------------------------
    print(f"Коллекция: {COLLECTION_NAME} · точек: {total} · модель: {MODEL_NAME}")
    if keywords:
        print(f"Keyword-буст: +{BOOST_VALUE:.2f} для {BOOST_SOURCE} "
              f"(совпало: {', '.join(keywords)})")
    print("-" * 72)

    any_boosted = False
    for rank, hit in enumerate(hits, start=1):
        payload = hit["payload"]
        mark = f" {BOOST_MARK}" if hit["boosted"] else ""
        any_boosted = any_boosted or hit["boosted"]
        print(f"{rank}. score={hit['score']:.3f}{mark}  "
              f"{payload.get('source', '?')}  "
              f"стр. {payload.get('page', '?')}  "
              f"чанк {payload.get('chunk_index', '?')}")
        print(f"   {preview(payload.get('text', ''))}")

    if any_boosted:
        print("-" * 72)
        print(f"{BOOST_MARK} — score увеличен на {BOOST_VALUE:.2f} "
              f"(keyword-буст по {BOOST_SOURCE}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
