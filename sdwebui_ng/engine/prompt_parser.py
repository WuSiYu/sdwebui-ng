"""Exact A1111 Prompt Comment Filter, Lark Step Scheduler ([A|B], [from:to:when]), and Attention Weight Parser."""

from __future__ import annotations

import lark
import re
from typing import Any


_COMMENT_RE = re.compile(r"(?<!\\)#.*$", re.MULTILINE)


def strip_prompt_comments(text: str, enabled: bool = True) -> str:
    if not enabled or "#" not in text:
        return text
    return _COMMENT_RE.sub("", text).replace(r"\#", "#")


_SCHEDULE_PARSER = lark.Lark(
    r"""
!start: (prompt | /[][():]/+)*
prompt: (emphasized | scheduled | alternate | plain | WHITESPACE)*
!emphasized: "(" prompt ")"
        | "(" prompt ":" prompt ")"
        | "[" prompt "]"
scheduled: "[" [prompt ":"] prompt ":" [WHITESPACE] NUMBER [WHITESPACE] "]"
alternate: "[" prompt ("|" [prompt])+ "]"
WHITESPACE: /\s+/
plain: /([^\\\[\]():|]|\\.)+/
%import common.SIGNED_NUMBER -> NUMBER
"""
)


def get_prompt_schedules(
    prompts: list[str],
    base_steps: int,
    hires_steps: int | None = None,
    use_old_scheduling: bool = False,
) -> list[list[tuple[int, str]]]:
    """
    Exact A1111 `get_learned_conditioning_prompt_schedules`.
    Returns for each prompt a list of `(end_at_step, active_prompt_str)` sorted by `end_at_step`.
    """
    if hires_steps is None or use_old_scheduling:
        int_offset = 0
        flt_offset = 0.0
        steps = base_steps
    else:
        int_offset = base_steps
        flt_offset = 1.0
        steps = hires_steps

    def collect_steps(n_steps: int, tree: lark.Tree) -> list[int]:
        res = [n_steps]

        class _Collect(lark.Visitor):
            def scheduled(self, t: lark.Tree) -> None:
                s = str(t.children[-2])
                v = float(s)
                if use_old_scheduling:
                    v = v * n_steps if v < 1 else v
                else:
                    if "." in s:
                        v = (v - flt_offset) * n_steps
                    else:
                        v = v - int_offset
                num_step = min(n_steps, int(v))
                t.children[-2] = num_step
                if num_step >= 1:
                    res.append(num_step)

            def alternate(self, _t: lark.Tree) -> None:
                res.extend(range(1, n_steps + 1))

        _Collect().visit(tree)
        return sorted(set(res))

    def at_step(step: int, tree: lark.Tree) -> str:
        class _AtStep(lark.Transformer):
            def scheduled(self, args: list[Any]):
                before, after, _, when, _ = args
                yield (before or ()) if step <= when else after

            def alternate(self, args: list[Any]):
                clean = ["" if not a else a for a in args]
                yield clean[(step - 1) % len(clean)]

            def start(self, args: list[Any]) -> str:
                def flatten(x: Any):
                    if isinstance(x, str):
                        yield x
                    else:
                        for g in x:
                            yield from flatten(g)

                return "".join(flatten(args))

            def plain(self, args: list[Any]):
                yield args[0].value

            def __default__(self, _data: Any, children: list[Any], _meta: Any):
                for c in children:
                    yield c

        return _AtStep().transform(tree)

    def build_one(p: str) -> list[tuple[int, str]]:
        try:
            tree = _SCHEDULE_PARSER.parse(p)
        except lark.exceptions.LarkError:
            return [(steps, p)]
        raw_sched = [(t, at_step(t, tree)) for t in collect_steps(steps, tree)]
        # Merge adjacent steps that resolved to the exact same string to minimize lookups
        merged: list[tuple[int, str]] = []
        for t, s in raw_sched:
            if merged and merged[-1][1] == s:
                merged[-1] = (t, s)
            else:
                merged.append((t, s))
        return merged if merged else [(steps, p)]

    unique_map = {p: build_one(p) for p in set(prompts)}
    return [unique_map[p] for p in prompts]


_RE_ATTENTION = re.compile(
    r"""
\\\(|
\\\)|
\\\[|
\\]|
\\\\|
\\|
\(|
\[|
:\s*([+-]?[.\d]+)\s*\)|
\)|
]|
[^\\()\[\]:]+|
:
""",
    re.X,
)

_RE_BREAK = re.compile(r"\s*\bBREAK\b\s*", re.S)


def parse_prompt_attention(text: str, enable_emphasis: bool = True) -> list[list[Any]]:
    """Exact A1111 `parse_prompt_attention`: returns list of `[segment_text, float_weight]` (or `['BREAK', -1]`)."""
    if not enable_emphasis:
        parts = re.split(_RE_BREAK, text)
        out: list[list[Any]] = []
        for i, p in enumerate(parts):
            if i > 0:
                out.append(["BREAK", -1])
            out.append([p, 1.0])
        return out or [["", 1.0]]

    res: list[list[Any]] = []
    round_brackets: list[int] = []
    square_brackets: list[int] = []

    round_mult = 1.1
    square_mult = 1.0 / 1.1

    def multiply_range(start_pos: int, mult: float) -> None:
        for p in range(start_pos, len(res)):
            res[p][1] *= mult

    for m in _RE_ATTENTION.finditer(text):
        tok = m.group(0)
        weight = m.group(1)

        if tok.startswith("\\"):
            res.append([tok[1:], 1.0])
        elif tok == "(":
            round_brackets.append(len(res))
        elif tok == "[":
            square_brackets.append(len(res))
        elif weight is not None and round_brackets:
            try:
                w_val = float(weight)
            except ValueError:
                w_val = 1.0
            multiply_range(round_brackets.pop(), w_val)
        elif tok == ")" and round_brackets:
            multiply_range(round_brackets.pop(), round_mult)
        elif tok == "]" and square_brackets:
            multiply_range(square_brackets.pop(), square_mult)
        else:
            parts = re.split(_RE_BREAK, tok)
            for i, part in enumerate(parts):
                if i > 0:
                    res.append(["BREAK", -1])
                res.append([part, 1.0])

    for pos in round_brackets:
        multiply_range(pos, round_mult)
    for pos in square_brackets:
        multiply_range(pos, square_mult)

    if not res:
        res = [["", 1.0]]

    i = 0
    while i + 1 < len(res):
        if res[i][1] == res[i + 1][1] and res[i][0] != "BREAK" and res[i + 1][0] != "BREAK":
            res[i][0] += res[i + 1][0]
            res.pop(i + 1)
        else:
            i += 1

    return res
