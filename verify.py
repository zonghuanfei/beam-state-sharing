"""Check released evidence and recompute the published tables without a GPU."""
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read_traces(name):
    return [json.loads(row) for row in (RESULTS / (name + ".jsonl")).read_text().splitlines()]


def inspect_trials():
    archived = read_traces("decode_32")
    assert [{k: r[k] for k in ("id", "parents", "logit_sha256")} for r in archived] == read_traces("archive_declarations")
    total = {"decoder": 0, "layers": 0}
    for suite, widths in (("short", (64, 128, 256)), ("micro", (64, 128, 256)),
                          ("roll", (32,)), ("fresh", (128,)), ("final", (32,))):
        first = 30 if suite == "fresh" else 24 if suite in ("short", "micro") else 18
        for width in widths:
            name = f"{suite}_{width}"
            with (RESULTS / (name + ".csv")).open() as f:
                rows = list(csv.DictReader(f))
            ids = list(range(first, first + 6))
            assert sorted({int(r["input"]) for r in rows}) == ids, name
            assert all(int(r["width"]) == width and math.isfinite(float(r["elapsed_ms"]))
                       and float(r["elapsed_ms"]) > 0 for r in rows), name
            calls = {2, 6} if suite == "short" else {24} if width == 32 else {6}
            assert {int(r["calls"]) for r in rows} == calls, name
            total["layers" if suite == "micro" else "decoder"] += len(rows)
            if suite == "micro":
                continue
            traces = read_traces(name)
            key = "prompt" if suite == "short" else "id"
            assert [t[key] for t in traces] == ids, name
            assert all(t["width"] == width and len(t["ordered"]) == 64 for t in traces), name
            if suite != "short":
                assert all(set(t["methods"]) == {r["method"] for r in rows} for t in traces), name
    assert total == {"decoder": 1488, "layers": 1764}, total
    for x, y in zip(read_traces("roll_32"), read_traces("final_32")):
        assert all(x[k] == y[k] for k in ("prompt_hash", "parents", "ordered", "last"))
    print("Timing rows in v0.3.0", total, flush=True)


def main():
    if not __debug__:
        raise SystemExit("Run Python without -O so all checks are enabled.")
    inspect_trials()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        dest = base / "results"
        shutil.copytree(RESULTS, dest)
        for path in ROOT.glob("*.py"):
            shutil.copyfile(path, base / path.name)
        outputs = [p.relative_to(RESULTS) for p in RESULTS.rglob("*.csv")
                   if p.parent.name == "paper" or p.stem in
                   {"times", "checks", "effects", "summary", "identity", "comparisons"}]
        assert len(outputs) == 15
        for path in outputs:
            (dest / path).unlink()
        for script in ("counts", "nested_check", "summarize", "summarize_pg19",
                       "check_identity", "audit_wide", "paper_tables"):
            run = subprocess.run([sys.executable, "-B", script + ".py"], cwd=base,
                                 capture_output=True, text=True, encoding="utf-8", errors="replace")
            if run.returncode:
                raise SystemExit(script + " failed\n" + run.stdout[-800:] + run.stderr)
            print("PASS", script, flush=True)
        for path in outputs:
            a, b = (p.joinpath(path).read_text(encoding="utf8") for p in (dest, RESULTS))
            if a != b:
                raise SystemExit(f"Recomputed data differ in {path}")
        print("PASS All 15 derived CSV files match, including the nine paper data files.")


if __name__ == "__main__":
    main()
