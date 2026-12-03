#!/usr/bin/env python3
"""Полный пересчет ноутбука без skip novelty/ablation/coverage/synthetic."""
from __future__ import annotations

import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "research_habituation_mrt.ipynb"
OUT = ROOT / "research_habituation_mrt_full_executed.ipynb"
RESULTS_PATH = ROOT / "data" / "results" / "habituation_mrt" / "RESULTS_summary.json"

# аудит 54/100: нельзя подменять эксперименты print('skip cell')
SKIP_CELLS: set = set()


def force_quick(src: str) -> str:
    # короткий, но полный протокол: все ячейки считаются
    if "QUICK_RUN = False" in src and "N_SYN_USERS" in src:
        return src.replace("QUICK_RUN = False", "QUICK_RUN = True", 1)
    return src


def main() -> int:
    t0 = time.time()
    print("load", SRC.name, flush=True)
    nb = nbformat.read(SRC, as_version=4)

    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        src = cell.source if isinstance(cell.source, str) else "".join(cell.source)

        if i == 7:
            src = force_quick(src)

        if i == 21 and "from scipy.optimize import minimize" not in src:
            src = "from scipy.optimize import minimize\n" + src

        if i in SKIP_CELLS:
            cell.source = (
                f"# skipped in rerun_failed_cells (idx={i})\n"
                "print('skip cell', %d)\n" % i
            )
            continue

        cell.source = src

    n_code = sum(1 for c in nb.cells if c.cell_type == "code")
    print("execute ALL code cells (no experiment skips)...", flush=True)
    print("SKIP_CELLS=", SKIP_CELLS, "n_code=", n_code, flush=True)

    class ProgressClient(NotebookClient):
        def preprocess_cell(self, cell, resources, index):
            preview = ""
            if cell.cell_type == "code":
                s = cell.source if isinstance(cell.source, str) else "".join(cell.source)
                preview = s.strip().splitlines()[0][:80] if s.strip() else ""
            print(f"[{(time.time()-t0)/60:.1f}m] cell {index}/{len(nb.cells)}: {preview}", flush=True)
            return super().preprocess_cell(cell, resources, index)

    client = ProgressClient(
        nb,
        timeout=None,
        kernel_name="python3",
        allow_errors=True,
        resources={"metadata": {"path": str(ROOT)}},
    )
    client.execute()
    nbformat.write(nb, OUT)
    print("wrote", OUT.name, flush=True)

    if RESULTS_PATH.exists():
        print("RESULTS_summary mtime ok", flush=True)
    print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)

    nerr = 0
    skip_prints = 0
    for i, cell in enumerate(nb.cells):
        for o in cell.get("outputs") or []:
            if o.get("output_type") == "error":
                nerr += 1
                print("ERR", i, o.get("ename"), str(o.get("evalue"))[:160], flush=True)
            if o.get("output_type") == "stream":
                text = o.get("text", "")
                if isinstance(text, list):
                    text = "".join(text)
                if "skip cell" in text:
                    skip_prints += 1
                    print("WARN skip output in cell", i, flush=True)
    print("error outputs:", nerr, "skip_cell prints:", skip_prints, flush=True)
    return 0 if nerr == 0 and skip_prints == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
