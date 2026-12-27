"""Save five additional deterministic permutations for a separate robustness run."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    out = ROOT / "protocol" / "extra"
    out.mkdir(exist_ok=True)
    for dataset in json.loads((ROOT / "tools/data_manifest.json").read_text()):
        n = dataset["N"]
        p = np.stack([np.random.Generator(np.random.PCG64(s)).permutation(n) + 1
                      for s in range(20261227, 20261232)], axis=1)
        np.savetxt(out / (dataset["name"] + ".csv"), p, fmt="%d", delimiter=",")
