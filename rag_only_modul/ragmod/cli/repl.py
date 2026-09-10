"""Интерактивный REPL и композиционный корень модуля.

Читает конфиг, собирает конкретные реализации LLM / эмбеддингов / хранилищ,
проводит их в ``ResearchPipeline`` и крутит цикл ввода. Порт cli/repl.py
основного проекта без команд управления доверенными источниками — веб-поиска
здесь нет, а единственный корпус лежит в ``docs/``.
"""

from __future__ import annotations

import logging
import sys
from typing import List

from ..core import config as config_mod
from ..core.agents.coordinator import Coordinator
from ..core.agents.specializations import new_all_agents
from ..core.critic import CriticService
from ..core.judge import JudgeService
from ..core.memory import WorldModel
from ..core.models import (
    CriticConfig,
    DomainError,
    ErrNoDocuments,
    QueryRequest,
    strategy_for,
)
from ..core.pipeline import PipelineConfig, ResearchPipeline
from ..core.planner import PlanService
from ..ingest.factory import (
    build_embedder,
    build_giga,
    build_indexer,
    build_llm,
    build_retriever,
    build_store,
)
from ..llm.counting import CountingLLM
from ..store.worldmodel_sqlite import WorldModelStore

# Один локальный пользователь (порт defaultEvalUserID из Go).
USER_ID = 1

HELP = """\
Команды:
  /help                 — эта справка
  /ask <вопрос>         — задать вопрос (по умолчанию любой текст = вопрос)
  /strategy <тип>       — стратегия: quick | standard | deep (текущая: {strategy})
  /docs                 — состояние корпуса локальных документов
  /ingest [--reindex]   — проиндексировать PDF из docs/ в векторную БД
  /verbose              — переключить показ промежуточных шагов агента
  /exit, /quit          — выход
"""


class Repl:
    def __init__(self) -> None:
        config_mod.load_dotenv_if_present()
        self.cfg = config_mod.load()

        logging.basicConfig(
            level=getattr(logging, self.cfg.log_level.upper(), logging.INFO),
            format="%(levelname)s %(name)s: %(message)s",
            stream=sys.stderr,
        )
        if self.cfg.log_level.upper() != "DEBUG":
            for noisy in ("httpx", "httpcore", "urllib3", "chromadb", "filelock"):
                logging.getLogger(noisy).setLevel(logging.WARNING)

        # Один GigaChat-клиент на процесс: чат и эмбеддинги делят OAuth-токен.
        self.giga = build_giga(self.cfg)
        self.counting = CountingLLM(build_llm(self.cfg, self.giga))

        # Векторная БД и эмбеддер строятся один раз и переиспользуются
        # ретривом, /docs и /ingest.
        self.store = build_store(self.cfg)
        self.embedder = build_embedder(self.cfg, self.giga)
        self.retriever = build_retriever(self.cfg, store=self.store, embedder=self.embedder)

        self.wm_store = WorldModelStore(self.cfg.db_path)

        world_model = WorldModel(self.wm_store, self.counting)
        agents = new_all_agents(self.counting)
        coordinator = Coordinator(agents, self.counting)
        critic = CriticService(self.counting, CriticConfig(max_retries=2, strict_mode=False))
        judge = JudgeService(self.counting)
        # План строится тем же клиентом: его запросы должны попадать в счётчик /verbose.
        planner = PlanService(self.counting)

        self.pipeline = ResearchPipeline(
            llm_client=self.counting,
            config=PipelineConfig(
                rag_min_hits=self.cfg.rag_min_hits,
                rag_judge_min_confidence=self.cfg.rag_judge_min_confidence,
            ),
            retriever=self.retriever,
            critic=critic,
            critic_config=CriticConfig(max_retries=2, strict_mode=False),
            world_model=world_model,
            coordinator=coordinator,
            counting_llm=self.counting,
            judge=judge,
            planner=planner,
        )

        self.strategy_name = self.cfg.default_strategy
        self.verbose = False

    # ------------------------------------------------------------------ #
    # Цикл
    # ------------------------------------------------------------------ #

    def run(self) -> None:
        self._banner()
        while True:
            try:
                line = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nПока!")
                return
            if not line:
                continue
            if line.startswith("/"):
                if self._command(line):
                    return
            else:
                self._ask(line)

    # ------------------------------------------------------------------ #
    # Команды
    # ------------------------------------------------------------------ #

    def _command(self, line: str) -> bool:
        """Обработать slash-команду. True — выйти из REPL."""
        parts = line.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("/exit", "/quit"):
            print("Пока!")
            return True
        if cmd == "/help":
            print(HELP.format(strategy=self.strategy_name))
        elif cmd == "/verbose":
            self.verbose = not self.verbose
            print(f"verbose: {'on' if self.verbose else 'off'}")
        elif cmd == "/strategy":
            self._set_strategy(args)
        elif cmd == "/docs":
            self._docs_status()
        elif cmd == "/ingest":
            self._ingest(args)
        elif cmd == "/ask":
            self._ask(" ".join(args))
        else:
            print(f"Неизвестная команда: {cmd}. /help — список команд.")
        return False

    def _set_strategy(self, args: List[str]) -> None:
        if not args or args[0] not in ("quick", "standard", "deep"):
            print("Использование: /strategy quick|standard|deep")
            return
        self.strategy_name = args[0]
        print(f"Стратегия: {self.strategy_name}")

    # ------------------------------------------------------------------ #
    # Вопрос
    # ------------------------------------------------------------------ #

    def _ask(self, text: str) -> None:
        if not text.strip():
            return
        strategy = strategy_for(self.strategy_name)
        req = QueryRequest(user_id=USER_ID, text=text, strategy=strategy)

        def trace(stage: str, detail: str) -> None:
            if self.verbose:
                print(f"  · [{stage}] {detail}")

        print(f"\n… обрабатываю ({self.strategy_name})…")
        try:
            resp = self.pipeline.process(req, trace=trace)
        except DomainError as exc:
            if exc is ErrNoDocuments:
                print("В документах ничего не найдено. Положите PDF в "
                      f"{self.cfg.docs_dir} и выполните /ingest "
                      "(или снизьте RAG_MIN_SCORE — калибруется через "
                      "`python -m ragmod.ingest --probe \"<вопрос>\"`).")
            else:
                print(f"Ошибка: {exc}")
            return
        except Exception as exc:  # noqa: BLE001 - REPL не должен падать
            print(f"Не удалось обработать запрос: {exc}")
            return

        print("\n" + resp.text + "\n")
        if resp.sources:
            print("Источники:")
            for ref in resp.sources:
                print(f"  {ref.marker} {ref.title} — {ref.url}  ({ref.trust_level.value})")
        print(f"\n[LLM-запросов: {resp.usage.llm_requests}]")

    # ------------------------------------------------------------------ #
    # Локальные документы (RAG)
    # ------------------------------------------------------------------ #

    def _docs_status(self) -> None:
        if self.retriever is None:
            print("RAG недоступен: не установлен chromadb (`pip install chromadb`).")
            return
        chunks = self.retriever.count()
        indexer = build_indexer(self.cfg, store=self.store, embedder=self.embedder)
        manifest = indexer.load_manifest() if indexer is not None else {}
        print(f"Каталог документов: {self.cfg.docs_dir}")
        print(f"Векторная БД:       {self.cfg.vectordb_path}")
        print(f"Эмбеддинги:         {self.cfg.embedding_provider} / {self.embedder.model}")
        print(f"Документов:         {len(manifest)}")
        print(f"Чанков:             {chunks}")
        print(f"Пороги: RAG_TOP_K={self.cfg.rag_top_k} "
              f"RAG_MIN_SCORE={self.cfg.rag_min_score:.2f} "
              f"RAG_MIN_HITS={self.cfg.rag_min_hits} "
              f"RAG_JUDGE_MIN_CONFIDENCE={self.cfg.rag_judge_min_confidence:.2f}")
        print(f"Чанки:  RAG_CHUNK_SIZE={self.cfg.rag_chunk_size} "
              f"RAG_CHUNK_OVERLAP={self.cfg.rag_chunk_overlap}")
        if not chunks:
            print("Корпус пуст — выполните /ingest или `python -m ragmod.ingest`.")

    def _ingest(self, args) -> None:
        """Индексация из REPL. Для больших корпусов лучше `python -m ragmod.ingest`:
        разбор PDF занимает минуты и блокирует ввод."""
        indexer = build_indexer(self.cfg, store=self.store, embedder=self.embedder)
        if indexer is None:
            print("RAG недоступен: не установлен chromadb (`pip install chromadb`).")
            return
        reindex = "--reindex" in args
        try:
            stats = indexer.index(self.cfg.docs_dir, reindex=reindex, progress=print)
        except Exception as exc:  # noqa: BLE001
            print(f"Ошибка индексации: {exc}")
            return
        print(f"Готово: проиндексировано {stats.files_indexed}, "
              f"без изменений {stats.files_skipped}, ошибок {stats.files_failed}, "
              f"чанков добавлено {stats.chunks_indexed}.")
        for err in stats.errors:
            print(f"  - {err}")

    # ------------------------------------------------------------------ #
    # Баннер
    # ------------------------------------------------------------------ #

    def _banner(self) -> None:
        chat_model = (self.cfg.gigachat_chat_model
                      if self.cfg.llm_provider == "gigachat" else "mock")
        print("=" * 68)
        print(" RAG-агент по локальным документам (без интернета)")
        print(f" LLM: {self.cfg.llm_provider} ({chat_model})")
        print(f" Документы: {self._rag_banner()}")
        print(f" Стратегия: {self.strategy_name}.  /help — команды.")
        if self.cfg.llm_provider == "mock":
            print(" ⚠ LLM в MOCK-режиме (не заданы GIGACHAT_BASE_URL / GIGACHAT_OAUTH_URL).")
        if self.cfg.embedding_provider == "mock" and self.retriever is not None:
            print(" ⚠ Эмбеддинги в MOCK-режиме — поиск по документам неосмысленный.")
        print("=" * 68)

    def _rag_banner(self) -> str:
        if self.retriever is None:
            return "выключены (нет chromadb)"
        chunks = self.retriever.count()
        if chunks == 0:
            return "корпус пуст (/ingest)"
        return f"{chunks} чанк(ов), эмбеддинги: {self.embedder.model}"


def main() -> None:
    Repl().run()


if __name__ == "__main__":
    main()
