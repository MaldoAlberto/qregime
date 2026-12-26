"""Logical counts of every QASMBench circuit that qregime can read.

    git clone https://github.com/pnnl/QASMBench    # commit 357b942
    python research/case_studies/benchmark_counts.py path/to/QASMBench   # minutes

Selection, fixed before any cost was computed: the OpenQASM 2 file named like each
circuit directory, or else its only file that is not a transpiled copy, up to
20 MB, parsed within TIME_LIMIT seconds. Writes benchmark_counts.json with the counts and the reason
for every circuit left out.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "benchmark_counts.json")
TIME_LIMIT = 60
MAX_BYTES = 20_000_000


def count(path, queue):
    try:
        from qregime._qasm import load_pyzx
        from qregime.api import _gate_only_qasm
        from qregime.synthesis import synthesized_tcount
        with _gate_only_qasm(path) as clean:
            circuit = load_pyzx(clean).to_basic_gates()
        s = synthesized_tcount(circuit)
        queue.put({"n": circuit.qubits, "two_qubit": circuit.twoqubitcount(),
                   "t": s["tcount"], "rotations": s["rotations"], "exact_t": s["exact_t"]})
    except Exception as error:  # the reason is part of the result
        queue.put({"error": f"{type(error).__name__}: {error}".replace(os.path.dirname(path) + os.sep, "")[:200]})


def one(directory):
    files = [f for f in os.listdir(directory)
             if f.endswith(".qasm") and "transpiled" not in f]
    named = os.path.basename(directory) + ".qasm"
    if named in files:
        files = [named]
    if len(files) != 1:
        return {"error": f"{len(files)} OpenQASM 2 files"}
    path = os.path.join(directory, files[0])
    if os.path.getsize(path) > MAX_BYTES:
        return {"error": "file larger than 20 MB"}
    queue = mp.Queue()
    process = mp.Process(target=count, args=(path, queue), daemon=True)
    process.start()
    try:
        return queue.get(timeout=TIME_LIMIT)
    except Exception:
        return {"error": f"not parsed in {TIME_LIMIT} s"}
    finally:
        process.kill()


def main(root):
    from concurrent.futures import ThreadPoolExecutor
    names = [(size, d) for size in ("small", "medium", "large")
             for d in sorted(os.listdir(os.path.join(root, size)))
             if os.path.isdir(os.path.join(root, size, d))]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda x: one(os.path.join(root, *x)), names))
    out = {"source": "https://github.com/pnnl/QASMBench commit 357b942", "circuits": {}, "excluded": {}}
    for (size, name), row in zip(names, rows):
        if "error" in row:
            out["excluded"][f"{size}/{name}"] = row["error"]
        else:
            out["circuits"][f"{size}/{name}"] = row
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(len(out["circuits"]), "read;", len(out["excluded"]), "left out")
    for k, v in out["excluded"].items():
        print("  ", k, "|", v)


if __name__ == "__main__":
    main(sys.argv[1])
