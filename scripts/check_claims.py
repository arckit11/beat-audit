"""Build the README and docs from templates, or check that they still match the reports.

Templates are in docs/templates. {{ expression }} is filled from files in reports/. The check
fails if a published page differs from a fresh build, or if a template contains a hand-typed
result, meaning a number followed by % or "points" that is not a known constant.
"""

import json
import re
import sys
from typing import Any

import polars as pl

from beataudit.config import ROOT

TEMPLATES = ROOT / "docs" / "templates"
PLACES = {"README.md": ROOT / "README.md"}  # every other template goes to docs/
# Settings, targets and class limits from the plan. These are not results.
CONSTANTS = {"0", "1", "2", "3", "5", "10", "15", "20", "50", "90", "95", "97.5", "100", "2.5"}
TYPED = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?(?:%|percent|points?\b|percentage)")


def cell(file: str, column: str, **where: Any) -> Any:
    """One value of a CSV report. Fails unless exactly one row matches."""
    table = pl.read_csv(ROOT / "reports" / file)
    for name, value in where.items():
        table = table.filter(pl.col(name) == value)
    if len(table) != 1:
        raise LookupError(f"{file}: {len(table)} rows match {where}")
    return table[column][0]


def field(file: str, path: str) -> Any:
    """One value of a JSON report. path uses dots, for example ds2.classes.V.recall."""
    value = json.loads((ROOT / "reports" / file).read_text())
    for name in path.split("."):
        value = value[int(name)] if isinstance(value, list) else value[name]
    return value


def pct(value: float, digits: int = 1) -> str:
    """A share as a percentage, without the sign."""
    return f"{100 * value:.{digits}f}"


def build(text: str) -> str:
    names = {"cell": cell, "field": field, "pct": pct, "pl": pl, "ROOT": ROOT, "round": round, "abs": abs}
    return re.sub(r"\{\{(.+?)\}\}", lambda found: str(eval(found.group(1).strip(), names)), text)


def typed_results(text: str) -> list[str]:
    """Numbers that look like results but were typed by hand."""
    plain = re.sub(r"\{\{.+?\}\}", "", text)
    plain = re.sub(r"\]\([^)]*\)|`[^`]*`", "", plain)  # links and code
    return [found.group(0) for found in TYPED.finditer(plain) if found.group(1) not in CONSTANTS]


def main() -> int:
    writing = "--write" in sys.argv
    problems = []
    templates = sorted(TEMPLATES.glob("*.md"))
    if not templates:
        problems.append("no templates found")
    for template in templates:
        text = template.read_text()
        built, target = build(text), PLACES.get(template.name, ROOT / "docs" / template.name)
        problems += [f"{template.name}: typed by hand: {number}" for number in typed_results(text)]
        if writing:
            target.write_text(built)
        elif not target.exists() or target.read_text() != built:
            problems.append(f"{target.name} differs from the reports. Run make claims.")
    print("\n".join(problems) or f"{len(templates)} pages match the reports")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
