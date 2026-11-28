"""Regenerate docs/MODULE_STATUS.md from the real import graph.

Run from the repository root:  python scripts/module_status.py

The live/legacy split is derived from what the code actually imports, never
hand-maintained, so it cannot drift away from reality the way a prose inventory
does. "Legacy" here means *unreachable from any research entry point* - these
modules are still imported by tests, scripts and API routes, so they are not
dead code in the linker sense. They are dead in the product sense.
"""

from __future__ import annotations

import sys

if __package__ in {None, ""}:
    # scripts/operator.py shadows the stdlib `operator` module whenever this file
    # is run directly, because Python puts scripts/ first on sys.path. Every other
    # runner in this directory carries the same guard.
    sys.path.pop(0)

import collections
import pathlib
import re

RESEARCH_ENTRY_POINTS = (
    "minimal_v1",
    "watchtower",
    "watchtower_instrument_master",
    "cross_sectional_momentum",
    "defensive_low_volatility",
    "absolute_momentum_filter",
    "five_symbol_robustness",
    "risk_control_attribution",
    "forward_paper_validation",
)

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[1]
SERVICES = REPOSITORY_ROOT / "backend" / "app" / "services"
OUTPUT = REPOSITORY_ROOT / "docs" / "MODULE_STATUS.md"

_REFERENCE = re.compile(r"app\.services\.(\w+)")


def import_graph() -> dict[str, set[str]]:
    edges: dict[str, set[str]] = collections.defaultdict(set)
    for path in (REPOSITORY_ROOT / "backend" / "app").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        edges[path.stem] = {match.group(1) for match in _REFERENCE.finditer(text)}
    return edges


def reachable(edges: dict[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    stack = list(RESEARCH_ENTRY_POINTS)
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(edges.get(node, ()))
    return seen


def line_count(module: str) -> int:
    path = SERVICES / f"{module}.py"
    if not path.exists():
        return 0
    return len(path.read_text(encoding="utf-8", errors="ignore").splitlines())


def render(live: list[str], legacy: list[str]) -> str:
    lines = [
        "# Module status",
        "",
        "Generated from the import graph, not hand-maintained.",
        "Regenerate with `python scripts/module_status.py`.",
        "",
        f"## Live ({len(live)} modules, {sum(map(line_count, live)):,} lines)",
        "",
        "Reachable from the research entry points (`minimal_v1`, `watchtower`, the four",
        "strategy engines, `forward_paper_validation`). This is the project.",
        "",
    ]
    lines += [f"- `{module}` ({line_count(module):,} lines)" for module in live]
    lines += [
        "",
        f"## Legacy ({len(legacy)} modules, {sum(map(line_count, legacy)):,} lines)",
        "",
        "Not reachable from any research entry point. Retained for historical evidence",
        "compatibility and still imported by tests, scripts and the API routes, so these",
        "files are not dead in the linker sense - they are dead in the *product* sense.",
        "Do not build on them.",
        "",
    ]
    lines += [f"- `{module}` ({line_count(module):,} lines)" for module in legacy]
    return "\n".join(lines) + "\n"


def main() -> int:
    edges = import_graph()
    seen = reachable(edges)
    modules = {path.stem for path in SERVICES.glob("*.py")} - {"__init__"}
    live = sorted(seen & modules)
    legacy = sorted(modules - seen)
    OUTPUT.write_text(render(live, legacy), encoding="utf-8")
    print(
        f"{OUTPUT.relative_to(REPOSITORY_ROOT)}: {len(live)} live, {len(legacy)} legacy"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
