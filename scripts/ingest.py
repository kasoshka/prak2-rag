#!/usr/bin/env python3
"""ingest.py — загрузка PDF из data/ в Qdrant."""

from __future__ import annotations

import argparse
import re
import sys
import uuid
from pathlib import Path

from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    OptimizersConfigDiff,
    PointStruct,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"

COLLECTION_NAME = "documents"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_SIZE = 384
DISTANCE = Distance.COSINE

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
MIN_CHUNK_LEN = 20
BATCH_SIZE = 64


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "").replace("\ufeff", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            print(f"  ! {pdf_path.name}, стр. {page_number}: {exc}", file=sys.stderr)
            text = ""
        text = normalize_text(text)
        if text:
            pages.append((page_number, text))
    return pages


def split_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size должен быть больше overlap")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sep = "\n\n"

    blocks: list[str] = []
    buffer = ""
    for para in paragraphs:
        if len(para) > chunk_size:
            if buffer:
                blocks.append(buffer)
                buffer = ""
            step = chunk_size - overlap
            for start in range(0, len(para), step):
                piece = para[start:start + chunk_size].strip()
                if piece:
                    blocks.append(piece)
                if start + chunk_size >= len(para):
                    break
            continue

        candidate = f"{buffer}{sep}{para}" if buffer else para
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            blocks.append(buffer)
            buffer = para
    if buffer:
        blocks.append(buffer)

    chunks: list[str] = []
    for i, block in enumerate(blocks):
        if i == 0:
            chunks.append(block)
            continue
        prev_tail = blocks[i - 1][-overlap:] if overlap else ""
        prefix = "" if prev_tail and block.startswith(prev_tail[:10]) else prev_tail
        merged = (prefix + block).strip() if prefix else block
        if len(merged) > chunk_size:
            merged = merged[:chunk_size].strip()
        chunks.append(merged)

    return [c for c in chunks if len(c) >= MIN_CHUNK_LEN]


def build_chunks(pdf_path: Path) -> list[dict]:
    pages = extract_pages(pdf_path)
    if not pages:
        print(f"  ! {pdf_path.name}: текст не извлечён", file=sys.stderr)
        return []

    full_text = ""
    page_spans = []
    for page_number, page_text in pages:
        if full_text:
            full_text += "\n\n"
        start = len(full_text)
        full_text += page_text
        page_spans.append((start, len(full_text), page_number))

    def page_for_offset(offset: int) -> int:
        for start, end, page_number in page_spans:
            if start <= offset < end:
                return page_number
        return page_spans[-1][2]

    result = []
    cursor = 0
    for chunk_index, chunk in enumerate(split_text(full_text)):
        pos = full_text.find(chunk[:60], cursor)
        if pos == -1:
            pos = full_text.find(chunk[:60])
        if pos == -1:
            pos = cursor
        cursor = pos
        result.append({
            "text": chunk,
            "source": pdf_path.name,
            "page": page_for_offset(pos),
            "chunk_index": chunk_index,
        })
    return result


def load_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def embed(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    vectors = model.encode(texts, batch_size=32,
                           normalize_embeddings=True,
                           show_progress_bar=False)
    return [v.tolist() for v in vectors]


def ensure_collection(client: QdrantClient, recreate: bool) -> None:
    exists = client.collection_exists(COLLECTION_NAME)
    if exists and recreate:
        client.delete_collection(COLLECTION_NAME)
        exists = False
    if exists:
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=DISTANCE,
            on_disk=False,
        ),
        hnsw_config=HnswConfigDiff(
            m=16,
            ef_construct=100,
            full_scan_threshold=10_000,
            max_indexing_threads=0,
            on_disk=False,
        ),
        optimizers_config=OptimizersConfigDiff(
            default_segment_number=2,
            indexing_threshold=20_000,
        ),
    )


def make_point_id(source: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}::{chunk_index}"))


def upsert_chunks(client: QdrantClient, model: SentenceTransformer,
                  all_chunks: list[dict]) -> int:
    uploaded = 0
    for start in range(0, len(all_chunks), BATCH_SIZE):
        batch = all_chunks[start:start + BATCH_SIZE]
        vectors = embed(model, [c["text"] for c in batch])
        points = [
            PointStruct(
                id=make_point_id(c["source"], c["chunk_index"]),
                vector=vector,
                payload={
                    "text": c["text"],
                    "source": c["source"],
                    "page": c["page"],
                    "chunk_index": c["chunk_index"],
                },
            )
            for c, vector in zip(batch, vectors)
        ]
        client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
        uploaded += len(points)
    return uploaded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--qdrant-api-key", default=None)
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--recreate", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)

    if not data_dir.is_dir():
        print(f"Папка не найдена: {data_dir}", file=sys.stderr)
        return 1

    pdf_files = sorted(data_dir.glob("*.pdf"), key=lambda p: p.name.lower())
    if not pdf_files:
        print(f"В {data_dir} нет PDF-файлов", file=sys.stderr)
        return 1

    per_file: dict[str, list[dict]] = {}
    for pdf_path in pdf_files:
        per_file[pdf_path.name] = build_chunks(pdf_path)

    all_chunks = [c for chunks in per_file.values() for c in chunks]
    if not all_chunks:
        print("Не удалось получить ни одного чанка", file=sys.stderr)
        return 1

    client = QdrantClient(url=args.qdrant_url, api_key=args.qdrant_api_key)
    ensure_collection(client, recreate=args.recreate)

    uploaded = upsert_chunks(client, load_model(), all_chunks)

    for source, chunks in per_file.items():
        print(f"{source}: {len(chunks)} чанков")
    print(f"Всего загружено: {uploaded}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
