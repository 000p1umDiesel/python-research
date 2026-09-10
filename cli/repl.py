"""Interactive terminal chat — replaces the Telegram transport (internal/telegram).

Wires the whole agent core together (composition root) and runs a REPL: user input is
treated as a research question and pushed through ResearchPipeline. Slash-commands manage
the session and trusted sources.
"""

from __future__ import annotations

import logging
import sys
from typing import List

from core import config as config_mod
from core.agents.coordinator import Coordinator
from core.agents.specializations import new_all_agents
from core.cache import TTLCache
from core.critic import CriticService
from core.memory import WorldModel
from core.models import (
    CriticConfig,
    DomainError,
    ErrNoSources,
    QueryRequest,
    TrustLevel,
    strategy_for,
)
from core.judge import JudgeService
from core.pipeline import PipelineConfig, ResearchPipeline
from core.planner import PlanService
from core.sources import SourceStore
from llm.counting import CountingLLM
from search.counting import CountingSearch
from store.worldmodel_sqlite import WorldModelStore

USER_ID = 1  # single local user (port of defaultEvalUserID)

HELP = """\
Команды:
  /help                 — эта справка
  /ask <вопрос>         — задать вопрос (по умолчанию любой текст = вопрос)
  /strategy <тип>       — стратегия: quick | standard | deep (текущая: {strategy})
  /sources              — показать доверенные источники
  /add <url>            — добавить источник
  /remove <id>          — удалить источник по id
  /trust <id> <уровень> — уровень доверия: high | medium | low
  /seed                 — импортировать встроенный список источников
  /docs                 — состояние корпуса локальных документов (RAG)
  /ingest [--reindex]   — проиндексировать PDF из docs/ в векторную БД
  /verbose              — переключить показ промежуточных шагов агента
  /clear                — очистить кеш поиска (сброс контекста сессии)
  /exit, /quit          — выход
"""

_TRUST_ALIASES = {
    "high": TrustLevel.HIGH, "высокий": TrustLevel.HIGH,
    "medium": TrustLevel.MEDIUM, "средний": TrustLevel.MEDIUM,
    "low": TrustLevel.LOW, "низкий": TrustLevel.LOW,
}


def _build_llm(cfg: config_mod.Config):
    if cfg.llm_provider == "openai":
        from llm.openai_client import OpenAIClient
        return OpenAIClient(
            api_key=cfg.openai_api_key,
            base_url=cfg.openai_base_url,
            model=cfg.openai_model,
            temperature=cfg.openai_temperature,
            timeout=cfg.openai_timeout_sec,
            max_retries=cfg.openai_max_retries,
        )
    from llm.mock import MockLLMClient
    return MockLLMClient()


def _build_retriever(cfg: config_mod.Config):
    """Ретрив по локальным документам; None, если RAG собрать не удалось."""
    try:
        from ingest.factory import build_retriever
    except ImportError:  # pragma: no cover
        return None
    try:
        return build_retriever(cfg)
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("cli.repl").warning("RAG недоступен: %s", exc)
        return None


def _build_search(cfg: config_mod.Config):
    if cfg.search_provider == "tavily":
        from search.tavily_client import TavilySearchClient
        return TavilySearchClient(api_key=cfg.tavily_api_key)
    from search.mock import MockSearchClient
    return MockSearchClient()


class Repl:
    def __init__(self) -> None:
        config_mod.load_dotenv_if_present()
        self.cfg = config_mod.load()

        logging.basicConfig(
            level=getattr(logging, self.cfg.log_level.upper(), logging.INFO),
            format="%(levelname)s %(name)s: %(message)s",
            stream=sys.stderr,
        )

        # LLM (wrapped for the verbose request tally) + search
        self.counting = CountingLLM(_build_llm(self.cfg))
        self.search = CountingSearch(_build_search(self.cfg))

        # stores
        seed_path = self.cfg.data_dir.parent / "core" / "seed_sources.json"
        self.sources = SourceStore(self.cfg.sources_path, seed_path)
        self.wm_store = WorldModelStore(self.cfg.db_path)

        # локальные документы (RAG): ретрив + судья достаточности
        self.retriever = _build_retriever(self.cfg)
        judge = JudgeService(self.counting)

        # core components
        world_model = WorldModel(self.wm_store, self.counting)
        agents = new_all_agents(self.counting)
        coordinator = Coordinator(agents, self.counting)
        critic = CriticService(self.counting, CriticConfig(max_retries=1, strict_mode=False))
        planner = PlanService(self.counting)

        self.pipeline = ResearchPipeline(
            sources=self.sources,
            llm_client=self.counting,
            search_client=self.search,
            cache=TTLCache(),
            config=PipelineConfig(
                cache_ttl_sec=self.cfg.cache_ttl_sec,
                search_timeout_sec=self.cfg.source_timeout_sec,
                rag_min_hits=self.cfg.rag_min_hits,
                rag_judge_min_confidence=self.cfg.rag_judge_min_confidence,
                rag_max_gaps=self.cfg.rag_max_gaps,
            ),
            critic=critic,
            critic_config=CriticConfig(max_retries=1, strict_mode=False),
            world_model=world_model,
            coordinator=coordinator,
            counting_llm=self.counting,
            counting_search=self.search,
            retriever=self.retriever,
            judge=judge,
            planner=planner,
        )

        self.strategy_name = self.cfg.default_strategy
        self.verbose = False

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
    # Commands
    # ------------------------------------------------------------------ #

    def _command(self, line: str) -> bool:
        """Handle a slash command. Returns True if the REPL should exit."""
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
        elif cmd == "/clear":
            self.pipeline._cache = TTLCache()
            print("Кеш поиска очищен.")
        elif cmd == "/strategy":
            self._set_strategy(args)
        elif cmd == "/sources":
            self._list_sources()
        elif cmd == "/add":
            self._add_source(args)
        elif cmd == "/remove":
            self._remove_source(args)
        elif cmd == "/trust":
            self._set_trust(args)
        elif cmd == "/seed":
            n = self.sources.import_seed()
            print(f"Импортировано источников: {n}")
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

    def _list_sources(self) -> None:
        srcs = self.sources.list()
        if not srcs:
            print("Источников нет. Добавьте через /add <url> или импортируйте /seed.")
            return
        for s in srcs:
            print(f"  [{s.id}] {s.name}  ({s.trust_level.value})  {s.url}")

    def _add_source(self, args: List[str]) -> None:
        if not args:
            print("Использование: /add <url>")
            return
        try:
            src = self.sources.add(args[0])
            print(f"Добавлен источник [{src.id}] {src.name}")
        except DomainError as exc:
            print(f"Ошибка: {exc}")

    def _remove_source(self, args: List[str]) -> None:
        if not args or not args[0].isdigit():
            print("Использование: /remove <id>")
            return
        try:
            self.sources.remove(int(args[0]))
            print("Источник удалён.")
        except DomainError as exc:
            print(f"Ошибка: {exc}")

    def _set_trust(self, args: List[str]) -> None:
        if len(args) < 2 or not args[0].isdigit():
            print("Использование: /trust <id> high|medium|low")
            return
        level = _TRUST_ALIASES.get(args[1].lower())
        if level is None:
            print("Уровень доверия: high | medium | low")
            return
        try:
            self.sources.set_trust_level(int(args[0]), level)
            print("Уровень доверия обновлён.")
        except DomainError as exc:
            print(f"Ошибка: {exc}")

    # ------------------------------------------------------------------ #
    # Query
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
            if exc is ErrNoSources:
                print("У вас нет источников. Добавьте /add <url> или импортируйте /seed.")
            else:
                print(f"Ошибка: {exc}")
            return
        except Exception as exc:  # noqa: BLE001 - never crash the REPL
            print(f"Не удалось обработать запрос: {exc}")
            return

        print("\n" + resp.text + "\n")
        if resp.sources:
            print("Источники:")
            for ref in resp.sources:
                tags = ref.trust_level.value
                if ref.segment:
                    tags += f", {ref.segment}"
                print(f"  {ref.marker} {ref.title} — {ref.url}  ({tags})")
        print(f"\n[LLM-запросов: {resp.usage.llm_requests}, "
              f"поисковых запросов: {resp.usage.search_requests}]")

    # ------------------------------------------------------------------ #
    # Локальные документы (RAG)
    # ------------------------------------------------------------------ #

    def _docs_status(self) -> None:
        if self.retriever is None:
            print("RAG недоступен: не установлен chromadb (`pip install chromadb`).")
            return
        from ingest.factory import build_indexer

        chunks = self.retriever.count()
        indexer = build_indexer(self.cfg)
        manifest = indexer.load_manifest() if indexer is not None else {}
        print(f"Каталог документов: {self.cfg.docs_dir}")
        print(f"Векторная БД:       {self.cfg.vectordb_path}")
        print(f"Эмбеддинги:         {self.cfg.embedding_provider} / "
              f"{'mock' if self.cfg.embedding_provider == 'mock' else self.cfg.embedding_model}")
        print(f"Документов:         {len(manifest)}")
        print(f"Чанков:             {chunks}")
        print(f"Пороги: RAG_TOP_K={self.cfg.rag_top_k} "
              f"RAG_MIN_SCORE={self.cfg.rag_min_score:.2f} "
              f"RAG_MIN_HITS={self.cfg.rag_min_hits} "
              f"RAG_JUDGE_MIN_CONFIDENCE={self.cfg.rag_judge_min_confidence:.2f}")
        if not chunks:
            print("Корпус пуст — выполните /ingest или `python -m ingest`.")

    def _ingest(self, args) -> None:
        """Индексация из REPL. Для больших корпусов лучше `python -m ingest`:
        разбор PDF занимает минуты и блокирует ввод."""
        from ingest.factory import build_indexer

        indexer = build_indexer(self.cfg)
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

    def _banner(self) -> None:
        print("=" * 60)
        print(" Fintech Researcher — терминальный агент")
        print(f" LLM: {self.cfg.llm_provider} ({self.cfg.openai_model})   "
              f"Поиск: {self.cfg.search_provider}")
        print(f" Документы (RAG): {self._rag_banner()}")
        print(f" Стратегия: {self.strategy_name}.  /help — команды.")
        if self.cfg.llm_provider == "mock" or self.cfg.search_provider == "mock":
            print(" ⚠ Работает в MOCK-режиме (нет ключей OPENAI_API_KEY / TAVILY_API_KEY).")
        if self.cfg.embedding_provider == "mock" and self.retriever is not None:
            print(" ⚠ Эмбеддинги в MOCK-режиме (нет EMBEDDING_API_KEY) — поиск по документам"
                  " неосмысленный.")
        print("=" * 60)


    def _rag_banner(self) -> str:
        if self.retriever is None:
            return "выключены (нет chromadb)"
        chunks = self.retriever.count()
        if chunks == 0:
            return "корпус пуст (/ingest)"
        model = ("mock" if self.cfg.embedding_provider == "mock"
                 else self.cfg.embedding_model)
        return f"{chunks} чанк(ов), эмбеддинги: {model}"


def main() -> None:
    Repl().run()


if __name__ == "__main__":
    main()
