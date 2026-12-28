"""Recompute the complete file results, location contrasts and paired intervals."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import export, images, panel, records
from .records import LEAD, METHODS, PER_SITE, PRIMARY, SAMPLES

DRAWS = 20000
SEED = {"validation": 372019, "test": 372020}


def rounded(x):
    return round(float(x), 9)


def contrast(first, second):
    """One minus a ratio of total file sizes, always favoring the first at positive values."""
    return rounded(1 - int(first.sum()) / int(second.sum()))


def wins(a, b):
    return [int(np.count_nonzero(x)) for x in (a < b, a == b, a > b)]


def grouped_draws(sites, ids, draws, seed):
    """Keep the observed number of sites in every zone × clear-cover stratum."""
    keys = {}
    for i in ids:
        row = sites[i]
        keys.setdefault((row["zone"], row["bin"]), []).append(i)
    if not keys or not all(len(g) >= 2 for g in keys.values()):
        raise ValueError("need replication in each stratum")
    rng = np.random.Generator(np.random.PCG64(seed))
    picks = []
    for group in keys.values():
        index = rng.integers(len(group), size=(draws, len(group)), dtype=np.int64)
        picks.append(np.asarray(group, dtype=np.int64)[index])
    return np.concatenate(picks, axis=1)


def interval(a, b, draws):
    if a.shape != b.shape or a.ndim != 1 or np.any(a <= 0) or np.any(b <= 0):
        raise ValueError("expected positive paired totals")
    values = 1 - a[draws].sum(1) / b[draws].sum(1)
    return [rounded(x) for x in np.quantile(values, [0.025, 0.975], method="linear")]


def panel_scores(sites, totals, idx, seed):
    draws = grouped_draws(sites, idx, DRAWS, seed)
    lead = totals[LEAD]
    compared = totals[PRIMARY]
    part = lead[idx]
    ref = compared[idx]
    res = {
        "sites": len(idx),
        "bytes": {k: int(v[idx].sum()) for k, v in totals.items()},
        "saving": contrast(part, ref),
        "interval": interval(lead, compared, draws),
        "site_wins_ties_losses": wins(part, ref),
        "draws_sha256": records.sha(draws.astype("<u2").tobytes()),
    }
    return res


def breakdown(sites, totals, role):
    n = len(sites)
    scope = {"all": list(range(n))}
    if role == "test":
        scope["seen_zones"] = [i for i, r in enumerate(sites) if r["zone"] in ("AF", "AS", "NA")]
        scope["unseen_zones"] = [i for i, r in enumerate(sites) if r["zone"] in ("OC", "SA")]
    intervals = {
        key: panel_scores(sites, totals, idx, SEED[role] + k)
        for k, (key, idx) in enumerate(scope.items())
    }
    for field in ("zone", "bin"):
        for value in sorted({r[field] for r in sites}):
            idx = [i for i, r in enumerate(sites) if r[field] == value]
            intervals[f"{field}_{value}"] = panel_scores(sites, totals, idx, SEED[role])
    return intervals


def location_rows(sites, totals):
    a = totals[LEAD]
    b = totals[PRIMARY]
    return [
        {
            "id": s["id"],
            "zone": s["zone"],
            "clear": int(s["clear"]),
            "bytes": {k: int(t[i]) for k, t in totals.items()},
            "saving": rounded(1 - a[i] / b[i]),
            "without_site_saving": rounded(1 - (a.sum() - a[i]) / (b.sum() - b[i])),
        }
        for i, s in enumerate(sites)
    ]


def diagnostics(rows, traces):
    packed = [r for r in traces if r["shift"] != "-1"]
    by_grid = {}
    for key in ("fine", "medium", "coarse"):
        by_grid[key] = sum(int(r[key]) for r in packed)
    return {
        "selected": dict(sorted(Counter(row["selected"] for row in rows).items())),
        "shifts": dict(sorted(Counter(t["shift"] for t in traces).items())),
        "literal_tiles": len(traces) - len(packed),
        "coded_side_bytes": sum(int(r["side_bytes"]) for r in traces),
        "points_on_coded_tiles": by_grid,
        "events": 4 * by_grid["fine"] + 6 * by_grid["medium"] + 3 * by_grid["coarse"],
        "large_medium_tiles": sum(int(r["medium"]) > 33**2 for r in packed),
        "large_coarse_tiles": sum(int(r["coarse"]) > 12**2 for r in packed),
    }


def score(role, folder=images.RECORDS):
    rows, _, traces = records.load(role, folder)
    sites = panel.sites(role)
    count = len(rows)
    files = {key: np.array([int(row[f"{key}_bytes"]) for row in rows], np.int64) for key in METHODS}
    totals = {k: t.reshape(-1, PER_SITE).sum(axis=1) for k, t in files.items()}
    lead = files[LEAD]
    ref = files[PRIMARY]
    params = export.FILES[LEAD].stat().st_size
    diff = int(ref.sum() - lead.sum())
    metrics = {}
    for key, col in files.items():
        n = int(col.sum())
        metrics[key] = {
            "bytes": n,
            "bits_per_sample": rounded(n * 8 / (SAMPLES * count)),
            "saving_by_lead": contrast(lead, col),
            "file_wins_ties_losses": wins(lead, col),
            "site_wins_ties_losses": wins(totals[LEAD], totals[key]),
        }
    auto = np.minimum(lead, files["eurosat-v1"])
    d = 1 - lead / ref
    locations = location_rows(sites, totals)
    return {
        "role": role,
        "files": count,
        "distinct_sources": len({r["sha256"] for r in rows}),
        "source_bytes": count * (2 * SAMPLES + records.HEADER),
        "model_ids": records.model_ids(),
        "lead": LEAD,
        "primary": PRIMARY,
        "measurements_sha256": records.sha((folder / f"{role}.csv").read_bytes()),
        "metrics": metrics,
        "draws": DRAWS,
        "seed": SEED[role],
        "panels": breakdown(sites, totals, role),
        "sites": locations,
        "file_contrasts": {
            "median": rounded(np.median(d)),
            "worst": [int(d.argmin()), rounded(d.min())],
            "best": [int(d.argmax()), rounded(d.max())],
        },
        "model_cost": {
            "bytes": params,
            "charged_once_saving": rounded(1 - (int(lead.sum()) + params) / int(ref.sum())),
            "first_strict_saving_files_at_mean": params * count // diff + 1 if diff > 0 else None,
            "mean_single_file_with_model": rounded(lead.mean() + params),
            "mean_control": rounded(ref.mean()),
        },
        "two_profile_auto": {
            "bytes": int(auto.sum()),
            "grid_chosen": int(np.count_nonzero(lead < files["eurosat-v1"])),
            "two_models_bytes": params + records.OLD.stat().st_size,
        },
        "diagnostics": diagnostics(rows, traces["joint"]),
    }


def payload(report):
    return (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("ascii")


def overlap(role, folder=images.RECORDS):
    training = images.RECORDS / "train-chips.csv"
    declared = json.loads((images.RECORDS / "train-streams.json").read_bytes())
    if records.sha(training.read_bytes()) != declared["sha256"]["chips.csv"]:
        raise ValueError("training hashes changed")
    pool = records.rows(training, records.CHIP, 300 * PER_SITE)
    with (records.ROOT / "study/records/transfer.csv").open("r", encoding="ascii", newline="") as f:
        old = {r["sha256"] for r in csv.DictReader(f)}
    groups = {"train": {r["sha256"] for r in pool}, "original": old}
    if role == "test":
        groups["validation"] = {r["sha256"] for r in records.load("validation")[0]}
    current = records.load(role, folder)[0]
    return {name: sum(r["sha256"] in known for r in current) for name, known in groups.items()}


def verify(role, folder=images.RECORDS, *, save=False):
    result = score(role, folder)
    path = folder / f"{role}-summary.json"
    data = payload(result)
    if save:
        images.store(path, data)
    if path.read_bytes() != data:
        raise ValueError("summary disagrees with individual files")
    print("exact file overlap", overlap(role, folder))
    print(role, records.sha(data))
    for name, row in result["metrics"].items():
        print(
            f"{name:<20} {row['bytes']:12,d} {row['bits_per_sample']:.6f} bps"
            f" {row['saving_by_lead']:8.2%} {row['site_wins_ties_losses']}"
        )
    print("primary interval", result["panels"]["all"]["interval"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roles", nargs="+", choices=["validation", "test"])
    p.add_argument("--folder", type=Path, default=images.RECORDS)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    for role in a.roles:
        verify(role, a.folder, save=a.save)


if __name__ == "__main__":
    main()
