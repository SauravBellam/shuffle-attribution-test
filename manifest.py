"""Reads the public file listing only (sizes and SHA-256 of the main-test checkpoints; no file contents). Writes manifest.txt."""
import json, os, re, subprocess
H = os.path.dirname(os.path.abspath(__file__))
C1 = eval(re.search(r'"main": dict\(c1=(\[[^]]*\])', open(f"{H}/run.py").read())[1])
rows = []
for s in sorted({c - d for c in C1 for d in (2000, 1000, 0)}):
    r = json.loads(subprocess.run(["curl", "-sSfL", "--retry", "3", f"https://huggingface.co/api/models/EleutherAI/pythia-160m-deduped/tree/step{s}"], capture_output=True, check=True).stdout)
    f = next(x for x in r if x["path"] == "pytorch_model.bin"); rows.append((s, f["size"], f["lfs"]["oid"]))
open(f"{H}/manifest.txt", "w").writelines(f"{s} {n} {h}\n" for s, n, h in rows)
print(len(rows), "checkpoints; sizes", {n for _, n, _ in rows}, "; different hashes", len({h for *_, h in rows}))
