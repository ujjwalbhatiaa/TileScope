"""Validate the recorded benchmark grid and build a portable report."""
import csv
import json
from pathlib import Path
from statistics import median
from math import isfinite

ROOT = Path(__file__).resolve().parent
PLANS = {(0, 1), (16, 1), (64, 1), (256, 1), (64, 4)}
LENGTHS = (256, 512, 1024, 2048, 4096)


def read_grid(path, mode):
    expected = {(n, b, w) for n in LENGTHS for b, w in PLANS}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            n, b, w = (int(row[k]) for k in ("n", "tile", "workers"))
            expected.remove((n, b, w))  # rejects duplicates and unknown plans
            samples = [float(row[f"t{i}_ms"]) for i in range(1, 6)]
            error = float(row["max_abs_error"])
            size = int(row["score_bytes"])
            if (row["mask"] != mode or row["d"] != "64"
                    or row["method"] != ("stream" if b else "dense")
                    or not all(isfinite(t) and t > 0 for t in samples)
                    or not 0 <= error <= 2e-5
                    or size != 4 * (b*w if b else n*n)):
                raise ValueError(f"Inconsistent benchmark row in {path.name}")
            yield dict(n=n, b=b, w=w, mask=mode, samples=samples,
                       ms=median(samples), error=error, size=size)
    if expected:
        raise ValueError(f"Missing measurements in {path.name}")


if __name__ == "__main__":
    files = {"results": "causal", "full": "full", "local": "local128"}
    data = [r for name, mode in files.items()
            for r in read_grid(ROOT / f"{name}.csv", mode)]
    template = (ROOT / "template.html").read_text()
    (ROOT / "index.html").write_text(template.replace("/*GRID*/[]", json.dumps(data)))
    print(f"Built index.html with {len(data)} configurations")
