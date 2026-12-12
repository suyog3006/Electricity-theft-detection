"""Build executed Jupyter notebooks from percent-format sources in notebooks/py/.

Each source uses ``# %%`` for code cells and ``# %% [markdown]`` for markdown cells
(markdown lines are written as ``# text``). Notebooks are executed top to bottom with the
current interpreter's kernel, so every figure and number in them is regenerated.

Usage:
    python scripts/build_notebooks.py 01 02        # build selected notebooks
    python scripts/build_notebooks.py --all
    python scripts/build_notebooks.py 01 --text    # also print text outputs (for review)
"""
from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "notebooks" / "py"
OUT_DIR = ROOT / "notebooks"
CELL_RE = re.compile(r"^# %%(.*)$")
if sys.platform == "win32":  # zmq needs a selector loop on Windows
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def parse(path: Path) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    cells: list[tuple[str, list[str]]] = []
    kind, buf = "code", []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = CELL_RE.match(line)
        if m:
            if buf and any(s.strip() for s in buf):
                cells.append((kind, buf))
            kind = "markdown" if "[markdown]" in m.group(1) else "code"
            buf = []
        else:
            buf.append(line)
    if buf and any(s.strip() for s in buf):
        cells.append((kind, buf))
    for kind, lines in cells:
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if kind == "markdown":
            text = "\n".join(re.sub(r"^# ?", "", s) for s in lines)
            nb.cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            nb.cells.append(nbformat.v4.new_code_cell("\n".join(lines)))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def text_outputs(nb: nbformat.NotebookNode) -> str:
    out = []
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        for o in c.get("outputs", []):
            if o.output_type == "stream":
                out.append(f"[{i}] {o.text.rstrip()}")
            elif o.output_type in ("execute_result", "display_data") and "text/plain" in o.data \
                    and "image/png" not in o.data:
                out.append(f"[{i}] {o.data['text/plain'].rstrip()}")
            elif o.output_type == "error":
                out.append(f"[{i}] ERROR {o.ename}: {o.evalue}")
    return "\n".join(out)


def build(src: Path, execute: bool = True, show_text: bool = False) -> Path:
    nb = parse(src)
    if execute:
        ep = ExecutePreprocessor(timeout=None, kernel_name="python3")
        ep.preprocess(nb, {"metadata": {"path": str(OUT_DIR)}})
    dest = OUT_DIR / f"{src.stem}.ipynb"
    nbformat.write(nb, dest)
    if show_text:
        print(text_outputs(nb))
    return dest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", help="notebook prefixes such as 01 02")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--text", action="store_true")
    a = ap.parse_args()
    srcs = sorted(SRC_DIR.glob("*.py"))
    if not a.all:
        srcs = [s for s in srcs if any(s.name.startswith(i) for i in a.ids)]
    if not srcs:
        print("no matching notebook sources", file=sys.stderr)
        return 1
    for s in srcs:
        print(f"building {s.name} ...", flush=True)
        print(f"  -> {build(s, not a.no_exec, a.text)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
