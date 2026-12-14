"""Offline consistency checks for the published aggregate tables."""
import csv
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "reports" / "boundary-20261214"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def main():
    train = json.loads((ROOT / "boundary-20261214-124025-519.json").read_text())["results"]
    market = json.loads((ROOT / "market-band-20261214-125142-101.json").read_text())
    with (ROOT / "market-band-20261214-125142-101.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 16, "missing conditions")
    check(all(n == 0 for n in market["order_mismatch"].values()), "sparse ordering")
    check(market["results"]["sparse"] == market["results"]["band"], "sparse outcomes")
    for arm, data in market["results"].items():
        subset = [r for r in rows if r["arm"] == arm]
        check(len(subset) == 4 and {r["phase"] for r in subset} == set(data["phases"]), arm)
        for j, key in enumerate(("rank1", "mAP", "raw50", "valid50")):
            total = 0
            for r in subset:
                phase = r["phase"]
                value = data["phases"][phase]["mean"][j]
                check(isclose(value, float(r[key])), (arm, phase, key))
                total += value - market["results"]["stage3"]["phases"][phase]["mean"][j]
            check(isclose(total * 25, data["delta_pp"][key][0], abs_tol=1e-9), key)
        for r in subset:
            ref = market["results"]["stage3"]["phases"][r["phase"]]["mean"][2]
            check(round(120 * (float(r["raw50"]) - ref)) == int(r["wins"]) - int(r["losses"]), arm)
    phases = ("clean", "heavy", "heavy_vertical", "texture")
    for arm, data in train.items():
        for key, delta, factor in (("top50", "r50_pp", 25 / 481), ("mAP", "map_pp", 25)):
            diff = sum(data[p][key] - train["stage3"][p][key] for p in phases)
            check(isclose(diff * factor, data[delta][0], abs_tol=1e-9), (arm, key))
    for role, extra in (("train", 9), ("market", 2), ("prcc", 0)):
        with (ROOT / f"envelope-{role}.csv").open(encoding="utf8") as f:
            check(sum(int(row["oracle_extra"]) for row in csv.DictReader(f)) == extra, role)
    print("Boundary aggregate checks passed")


if __name__ == "__main__":
    main()
