"""CLI индексации локальных PDF в векторную БД.

    python -m ragmod.ingest                       # проиндексировать docs/ (только изменения)
    python -m ragmod.ingest --reindex             # снести коллекцию и собрать заново
    python -m ragmod.ingest --stats               # состояние корпуса
    python -m ragmod.ingest --dry-run             # что было бы проиндексировано
    python -m ragmod.ingest --probe "вопрос"      # топ-K с сырыми скорами (калибровка RAG_MIN_SCORE)
    python -m ragmod.ingest --dump                # посмотреть чанки корпуса
    python -m ragmod.ingest --dump --doc a.pdf --full   # все чанки одного файла целиком
    python -m ragmod.ingest --show "a.pdf#c3"     # полный текст одного чанка
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ..core import config as config_mod

from .factory import build_embedder, build_indexer, build_store


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m ragmod.ingest",
        description="Индексация PDF из docs/ в локальную векторную БД",
    )
    p.add_argument("--docs", type=Path, default=None,
                   help="каталог с PDF (по умолчанию docs/ модуля)")
    p.add_argument("--reindex", action="store_true",
                   help="очистить коллекцию и проиндексировать всё заново")
    p.add_argument("--batch", type=int, default=0,
                   help="размер батча эмбеддингов (переопределяет EMBEDDING_BATCH_SIZE)")
    p.add_argument("--dry-run", action="store_true",
                   help="показать, что было бы проиндексировано, и выйти")
    p.add_argument("--stats", action="store_true",
                   help="показать состояние корпуса и выйти")
    p.add_argument("--probe", metavar="ЗАПРОС", default="",
                   help="прогнать запрос через ретрив и показать сырые скоры")
    p.add_argument("--dump", action="store_true",
                   help="показать чанки корпуса (с --doc — только одного документа)")
    p.add_argument("--show", metavar="CHUNK_ID", default="",
                   help="полный текст одного чанка, напр. 'отчет.pdf#c3'")
    p.add_argument("--doc", metavar="ФАЙЛ", default="",
                   help="ограничить --dump одним документом (имя как в --stats)")
    p.add_argument("--limit", type=int, default=0,
                   help="сколько чанков показать в --dump (0 = все)")
    p.add_argument("--full", action="store_true",
                   help="печатать чанки целиком, а не первые 300 символов")
    p.add_argument("--log-level", default="", help="переопределить LOG_LEVEL")
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)

    config_mod.load_dotenv_if_present()
    cfg = config_mod.load()
    if args.batch > 0:
        cfg.embedding_batch_size = args.batch
    level = (args.log_level or cfg.log_level).upper()
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    if level != "DEBUG":
        # http-клиенты и chromadb на INFO заваливают вывод построчным прогрессом
        for noisy in ("httpx", "httpcore", "urllib3", "chromadb", "filelock"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    docs_dir = args.docs or cfg.docs_dir
    store = build_store(cfg)
    if store is None:
        print("Векторное хранилище недоступно: установите chromadb "
              "(`pip install chromadb`).", file=sys.stderr)
        return 2

    embedder = build_embedder(cfg)
    print(f"Документы:   {docs_dir}")
    print(f"Векторная БД: {cfg.vectordb_path}")
    print(f"Эмбеддинги:  {cfg.embedding_provider} / {embedder.model}"
          + ("   [MOCK — без кредов GigaChat поиск будет неосмысленным]"
             if cfg.embedding_provider == "mock" else ""))
    print()

    if args.stats:
        return _stats(cfg, store, embedder)
    if args.show:
        return _show(store, args.show)
    if args.dump:
        return _dump(store, args.doc, args.limit, args.full)
    if args.probe:
        return _probe(cfg, store, embedder, args.probe, args.full)

    indexer = build_indexer(cfg, store=store, embedder=embedder)
    stats = indexer.index(
        docs_dir=docs_dir,
        reindex=args.reindex,
        dry_run=args.dry_run,
        progress=print,
    )

    print()
    print(f"Файлов найдено:       {stats.files_total}")
    print(f"Проиндексировано:     {stats.files_indexed}")
    print(f"Без изменений:        {stats.files_skipped}")
    print(f"Ошибок:               {stats.files_failed}")
    print(f"Чанков добавлено:     {stats.chunks_indexed}")
    print(f"Запросов эмбеддингов: {stats.embed_requests}")
    print(f"Всего чанков в БД:    {store.count()}")
    if stats.errors:
        print("\nОшибки:")
        for err in stats.errors:
            print(f"  - {err}")
    return 1 if stats.files_failed and not stats.files_indexed else 0


def _stats(cfg, store, embedder) -> int:
    from ..rag.indexer import Indexer

    indexer = Indexer(store, embedder, cfg.rag_manifest_path,
                      chunk_size=cfg.rag_chunk_size,
                      chunk_overlap=cfg.rag_chunk_overlap)
    manifest = indexer.load_manifest()
    print(f"Документов в манифесте: {len(manifest)}")
    print(f"Чанков в коллекции:     {store.count()}")
    print(f"Размерность векторов:   {store.dimension()}")
    print(f"Пороги: RAG_TOP_K={cfg.rag_top_k} RAG_MIN_SCORE={cfg.rag_min_score:.2f} "
          f"RAG_MIN_HITS={cfg.rag_min_hits} "
          f"RAG_JUDGE_MIN_CONFIDENCE={cfg.rag_judge_min_confidence:.2f}")
    print(f"Чанки:  RAG_CHUNK_SIZE={cfg.rag_chunk_size} "
          f"RAG_CHUNK_OVERLAP={cfg.rag_chunk_overlap}")
    if manifest:
        print("\nДокументы:")
        for rel, entry in sorted(manifest.items()):
            print(f"  {rel}: {entry.get('chunks', 0)} чанков, "
                  f"модель {entry.get('model', '?')}, {entry.get('indexed_at', '?')}")
    return 0


def _dump(store, doc_id: str, limit: int, full: bool) -> int:
    """Показать содержимое корпуса — чем именно оперируют агенты."""
    if doc_id:
        available = store.documents()
        if doc_id not in available:
            print(f"Документ {doc_id!r} не найден. Есть: {', '.join(available) or '—'}")
            return 1
    chunks = store.list_chunks(doc_id=doc_id, limit=limit)
    if not chunks:
        print("Корпус пуст.")
        return 0
    for hit in chunks:
        print("─" * 78)
        print(f"{hit.chunk_id}   стр. {hit.page or '?'}   {len(hit.text)} символов")
        if hit.heading:
            print(f"Раздел: {hit.heading}")
        print()
        print(_body(hit.text, full))
        print()
    print("─" * 78)
    print(f"Показано чанков: {len(chunks)}"
          + (f" (документ {doc_id})" if doc_id else ""))
    return 0


def _show(store, chunk_id: str) -> int:
    hit = store.get_chunk(chunk_id)
    if hit is None:
        print(f"Чанк {chunk_id!r} не найден. Список: `python -m ragmod.ingest --dump`")
        return 1
    print(f"{hit.chunk_id}   стр. {hit.page or '?'}   {len(hit.text)} символов")
    if hit.heading:
        print(f"Раздел: {hit.heading}")
    print("─" * 78)
    print(hit.text)
    return 0


def _body(text: str, full: bool) -> str:
    if full:
        return text
    flat = " ".join(text.split())
    return flat if len(flat) <= 300 else flat[:300] + " …"


def _probe(cfg, store, embedder, query: str, full: bool = False) -> int:
    """Показать топ-K БЕЗ отсечки — по этим числам и подбирается RAG_MIN_SCORE."""
    from ..rag.retriever import DocRetriever

    retriever = DocRetriever(store, embedder, top_k=cfg.rag_top_k, min_score=0.0)
    results = retriever.retrieve(query)
    if not results:
        print("Ничего не найдено (корпус пуст?).")
        return 0
    print(f"Запрос: {query}")
    print(f"Текущая отсечка RAG_MIN_SCORE={cfg.rag_min_score:.2f}, "
          f"RAG_MIN_HITS={cfg.rag_min_hits}\n")
    for i, r in enumerate(results, start=1):
        mark = "+" if r.score >= cfg.rag_min_score else "-"
        print(f"{mark} {r.score:.4f}  {r.title}   [{r.url.removeprefix('doc://')}]")
        if full:
            print()
            print(r.content)
            print()
        else:
            print(f"      {' '.join(r.content.split())[:200]} …")
    kept = sum(1 for r in results if r.score >= cfg.rag_min_score)
    print(f"\nПрошло бы отсечку: {kept} из {len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
