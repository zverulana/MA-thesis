#!/usr/bin/env python3
"""Полный прогон research_habituation_mrt.ipynb (QUICK_RUN=False)."""
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_IN = ROOT / "research_habituation_mrt.ipynb"
NB_OUT = ROOT / "research_habituation_mrt_full_executed.ipynb"


def main() -> int:
    t0 = time.time()
    print("FULL RUN start", time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    print("cwd", ROOT, flush=True)
    try:
        import nbformat
        from nbclient import NotebookClient
    except Exception as e:
        print("missing deps:", e, flush=True)
        return 2

    nb = nbformat.read(NB_IN, as_version=4)
    # проверка флага
    found = False
    for c in nb.cells:
        if c.get("cell_type") != "code":
            continue
        src = c.source if isinstance(c.source, str) else "".join(c.source)
        if "QUICK_RUN =" in src and "N_SYN_USERS" in src:
            print("config snippet:", [ln for ln in src.splitlines() if "QUICK_RUN" in ln][:2], flush=True)
            found = "QUICK_RUN = False" in src
            break
    if not found:
        print("WARNING: QUICK_RUN=False not found in config", flush=True)

    client = NotebookClient(
        nb,
        timeout=None,
        kernel_name="python3",
        allow_errors=True,
        resources={"metadata": {"path": str(ROOT)}},
    )
    try:
        client.execute()
        nbformat.write(nb, NB_OUT)
        print("Wrote", NB_OUT.name, flush=True)
    except Exception as e:
        print("EXECUTE ERROR:", e, flush=True)
        traceback.print_exc()
        # частичный результат все равно пишем
        try:
            nbformat.write(nb, NB_OUT)
            print("Partial notebook written", flush=True)
        except Exception:
            pass
        return 1
    print("FULL RUN done in %.1f min" % ((time.time() - t0) / 60.0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
