"""Точка входа: ``python -m ragmod.ingest`` индексирует docs/ в векторную БД."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
