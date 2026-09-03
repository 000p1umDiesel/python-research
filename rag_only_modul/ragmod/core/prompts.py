"""Prompt loading + rendering.

Prompts are copied VERBATIM from internal/prompts/templates into ./prompts. They use
Go ``text/template`` syntax, so this module implements the small subset actually used
by those files:

    {{.Field}}                       field access on the current context
    {{.}}                            the current item (used when ranging over strings)
    {{printf "%.2f" .Field}}         formatted field
    {{if .Field}}...{{else}}...{{end}}
    {{range .Field}}...{{end}}       iterate a list; body context becomes each item

Go does not trim whitespace unless ``{{-``/``-}}`` markers are used (none of our
templates do), so all literal text — including newlines — is preserved exactly.
"""

from __future__ import annotations

import re
from importlib import resources
from typing import Any, List, Optional

_TAG = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load(name: str) -> str:
    """Return raw template text (trailing/leading whitespace stripped, as Go's
    prompts.Text does)."""
    return resources.files("ragmod.core.templates").joinpath(name).read_text("utf-8").strip()


def text(name: str) -> str:
    """Static prompt (no templating). Mirrors Go prompts.Text."""
    return load(name)


def render(name: str, data: Optional[dict] = None) -> str:
    """Render a template file. Mirrors Go prompts.Render (result is stripped)."""
    nodes = _parse(_tokenize(load(name)))
    out: List[str] = []
    _exec(nodes, data or {}, out)
    return "".join(out).strip()


# --------------------------------------------------------------------------- #
# Tokenize / parse
# --------------------------------------------------------------------------- #

class _Node:
    pass


class _Text(_Node):
    def __init__(self, s: str) -> None:
        self.s = s


class _Action(_Node):
    def __init__(self, expr: str) -> None:
        self.expr = expr.strip()


class _If(_Node):
    def __init__(self, path: str) -> None:
        self.path = path
        self.then: List[_Node] = []
        self.otherwise: List[_Node] = []


class _Range(_Node):
    def __init__(self, path: str) -> None:
        self.path = path
        self.body: List[_Node] = []


def _tokenize(src: str) -> List[_Node]:
    tokens: List[_Node] = []
    pos = 0
    for m in _TAG.finditer(src):
        if m.start() > pos:
            tokens.append(_Text(src[pos:m.start()]))
        tokens.append(_Action(m.group(1)))
        pos = m.end()
    if pos < len(src):
        tokens.append(_Text(src[pos:]))
    return tokens


def _parse(tokens: List[_Node]) -> List[_Node]:
    root: List[_Node] = []
    stack: List[Any] = [("root", root)]

    def current() -> List[_Node]:
        return stack[-1][1]

    for tok in tokens:
        if isinstance(tok, _Text):
            current().append(tok)
            continue

        expr = tok.expr  # type: ignore[attr-defined]
        if expr.startswith("if "):
            node = _If(expr[3:].strip())
            current().append(node)
            stack.append(("if", node.then, node))
        elif expr == "else":
            top = stack[-1]
            if top[0] != "if":
                raise ValueError("unexpected {{else}}")
            node = top[2]
            stack[-1] = ("else", node.otherwise, node)
        elif expr.startswith("range "):
            node = _Range(expr[6:].strip())
            current().append(node)
            stack.append(("range", node.body, node))
        elif expr == "end":
            if len(stack) <= 1:
                raise ValueError("unexpected {{end}}")
            stack.pop()
        else:
            current().append(_Action(expr))

    return root


# --------------------------------------------------------------------------- #
# Evaluate
# --------------------------------------------------------------------------- #

def _resolve(path: str, ctx: Any) -> Any:
    """Resolve a dotted path like ``.Foo`` against ctx (dict/obj). ``.`` -> ctx."""
    path = path.strip()
    if path == ".":
        return ctx
    if not path.startswith("."):
        # a quoted string literal (used inside printf) — strip quotes
        if len(path) >= 2 and path[0] == '"' and path[-1] == '"':
            return path[1:-1]
        return path
    value: Any = ctx
    for part in path[1:].split("."):
        if part == "":
            continue
        if isinstance(value, dict):
            value = value.get(part)
        else:
            value = getattr(value, part, None)
    return value


def _truthy(value: Any) -> bool:
    """Go template truthiness: nil/false/0/""/empty-collection are falsy."""
    if value is None or value is False:
        return False
    if isinstance(value, (str, list, tuple, dict)):
        return len(value) > 0
    if isinstance(value, (int, float)):
        return value != 0
    return True


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _exec(nodes: List[_Node], ctx: Any, out: List[str]) -> None:
    for node in nodes:
        if isinstance(node, _Text):
            out.append(node.s)
        elif isinstance(node, _If):
            if _truthy(_resolve(node.path, ctx)):
                _exec(node.then, ctx, out)
            else:
                _exec(node.otherwise, ctx, out)
        elif isinstance(node, _Range):
            items = _resolve(node.path, ctx)
            if items:
                for item in items:
                    _exec(node.body, item, out)
        elif isinstance(node, _Action):
            out.append(_eval_action(node.expr, ctx))


def _eval_action(expr: str, ctx: Any) -> str:
    if expr.startswith("printf "):
        # printf "<fmt>" .Field
        m = re.match(r'printf\s+"([^"]*)"\s+(\S+)', expr)
        if not m:
            return ""
        go_fmt, path = m.group(1), m.group(2)
        value = _resolve(path, ctx)
        py_fmt = go_fmt.replace("%.2f", "{:.2f}")
        try:
            return py_fmt.format(value if value is not None else 0.0)
        except (ValueError, TypeError):
            return _fmt(value)
    return _fmt(_resolve(expr, ctx))
