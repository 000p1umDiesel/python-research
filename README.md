# Fintech Researcher — CLI (Python port)

Terminal, multi-agent fintech research assistant. This is a 1:1 port of the **agent
core** from the Go project (`../internal`): query expansion → domain-restricted web
search → specialist agents → synthesis → critic/reflection loop → persistent world-model
memory. All the heavy infra (Telegram, Postgres, Prometheus/Grafana, Docker, HTTP API)
is gone — this runs entirely from the terminal.

- **LLM:** any OpenAI-compatible endpoint via the official `openai` SDK.
- **Search:** Tavily via `tavily-python`.
- **Memory:** local SQLite (`data/worldmodel.db`).
- **Trusted sources:** local JSON (`data/sources.json`), managed from the REPL.

## Install

```bash
cd python
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # installs openai, tavily-python, python-dotenv
cp .env.example .env        # then fill in your keys
```

Requires Python 3.11+.

## Configure

Edit `.env` (see `.env.example` for the full list, including the ported `AGENT_*`
feature flags):

```
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1     # or e.g. https://openrouter.ai/api/v1
OPENAI_MODEL=gpt-4o-mini
SEARCH_PROVIDER=tavily
TAVILY_API_KEY=tvly-...
DEFAULT_STRATEGY=standard
```

If a key is missing, that provider silently falls back to a **mock**, so you can try the
full loop offline with `LLM_PROVIDER=mock SEARCH_PROVIDER=mock`.

## Run

```bash
python -m app
```

### Commands

| Command | Description |
|---|---|
| *(any text)* | Ask a research question |
| `/strategy quick\|standard\|deep` | Research depth (queries, results, critic on/off) |
| `/sources` | List trusted sources |
| `/add <url>` | Add a trusted source |
| `/remove <id>` | Remove a source |
| `/trust <id> high\|medium\|low` | Set a source's trust level |
| `/seed` | Import the bundled seed source list |
| `/verbose` | Toggle showing the agent's intermediate steps |
| `/clear` | Clear the search cache (reset session context) |
| `/help`, `/exit` | Help / quit |

Search is **restricted to your trusted-source domains** (as in the original). With no
sources, a query is rejected — add some with `/add` or `/seed` first.

## Sample session

```
$ python -m app
============================================================
 Fintech Researcher — терминальный агент
 LLM: openai (gpt-4o-mini)   Поиск: tavily
 Стратегия: standard.  /help — команды.
============================================================

> /seed
Импортировано источников: 35

> /strategy deep
Стратегия: deep

> /verbose
verbose: on

> Какой объём рынка BNPL в Европе в 2026?
… обрабатываю (deep)…
  · [expand] 5 search queries: [...]
  · [search] 27 sources gathered
  · [agents] used 2 agents: ['market-analyst', 'trends-analyst']
  · [critic] attempt 0: approved=False issues=2 needs_search=True
  · [critic] attempt 1: approved=True issues=0 needs_search=False

<ответ с ссылками [S1], [S2], …>

Источники:
  [S1] ... — https://...  (high)
  ...
[LLM-запросов: 9]
```

## Strategies

| Strategy | queries | results | critic | max agents | timeout |
|---|---|---|---|---|---|
| quick    | 1 | 5  | no  | 1 | 30s  |
| standard | 3 | 5  | no  | 2 | 60s  |
| deep     | 5 | 30 | yes | 4 | 180s |

## Layout

```
app/        entry point (python -m app)
cli/        REPL (composition root + commands)
core/       agent core: pipeline, critic, memory, agents/, models, prompts, templates/
llm/        OpenAI-compatible client + mock + call counter
search/     Tavily client + mock
store/      SQLite world-model store
```

## Notes on the port

- Prompts in `core/templates/` are copied **verbatim** from the Go project and rendered
  by a small `text/template`-subset renderer (`core/prompts.py`).
- Flaky-LLM JSON handling (brace-matching extraction, lenient regex parsing) is
  reproduced as-is.
- Prometheus/usage metering is dropped; a lightweight LLM-request count is kept only for
  the `/verbose` display.
- SQLite keyword fact-search uses `LIKE` (the Go version used Postgres russian
  full-text search) — behaviour is close for single-keyword lookups.
- The mock providers are prompt-aware (unlike the Go static test double) so the whole
  loop can run offline.
```
