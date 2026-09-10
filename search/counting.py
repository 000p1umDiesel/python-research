"""Счётчик поисковых запросов — пара к llm/counting.py.

Нужен, чтобы экономию поисковых кредитов можно было подтвердить, а не предположить:
число вызовов Tavily за запрос печатается рядом с числом LLM-запросов. Считаются
только реальные обращения к провайдеру — попадания в кеш конвейера сюда не доходят.
"""

from __future__ import annotations


class CountingSearch:
    def __init__(self, inner) -> None:
        self._inner = inner
        self.calls = 0

    def search(self, req):
        self.calls += 1
        return self._inner.search(req)
