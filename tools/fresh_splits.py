"""Construct the V3 robustness block using the same row universe as V1/V2."""
from pathlib import Path
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    out = ROOT / "protocol/fresh"
    out.mkdir(exist_ok=True)
    for d in json.loads((ROOT / "tools/data_manifest.json").read_text()):
        p = np.stack([np.random.Generator(np.random.PCG64(seed)).permutation(d["N"]) + 1
                      for seed in range(50001, 50006)], axis=1)
        np.savetxt(out / (d["name"] + ".csv"), p, fmt="%d", delimiter=",")
