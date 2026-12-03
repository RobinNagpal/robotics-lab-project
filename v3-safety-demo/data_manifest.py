"""Data manifests: a fingerprint for every picture, so each model version traces to its exact data.

Test plan P2-1. For each split under ``data/hands/images/`` it writes ``manifests/<split>.csv``: one row
per picture with its name, the v3 job (seed) it came from, and the SHA-256 of the picture, its label and its
depth picture. The SHA-256 of that CSV file is the split's fingerprint: change one pixel of one picture and it
changes.

``manifests/index.json`` then lists, for each split, its picture count, job seeds and fingerprint; for each
model version (v1 to v5, read from ``runs/<version>/args.yaml``), the splits it was trained on, validated on
and tested on, with one combined data fingerprint; and two overlap checks between test and development data
(no picture and no job seed in both).

    python data_manifest.py            # write the manifests and the index
    python data_manifest.py --check    # recompute and compare with the saved manifests (exit 1 on any change)
    python data_manifest.py --sealed   # the sealed test set: manifests/sealed/, with its own overlap check

The pictures themselves are not in git (``data/`` is ignored); the manifests are, so a later copy of the data
can be checked against them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "hands"
SEALED = HERE / "data" / "sealed"  # the sealed test set (dataset.py --split sealed), kept apart
OUT = HERE / "manifests"
SEALED_OUT = OUT / "sealed"
# Jobs 0 to 19 were run in the whole-system checks (v4, v5 nobody there), so the sealed set may not use them.
USED_JOBS = set(range(20))
COLUMNS = ["name", "seed", "image_sha256", "label_sha256", "depth_sha256"]
VERSIONS = ["v1", "v2", "v3", "v4", "v5"]
TEST_SPLIT = "test"
# The threshold is chosen on validation: "val" up to v3, "val" + "val_extra" from v4 on (evaluate.py, 30 Nov).
THRESHOLD_VALIDATION = {
    "v1": ["val"],
    "v2": ["val"],
    "v3": ["val"],
    "v4": ["val", "val_extra"],
    "v5": ["val", "val_extra"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def seeds_from_meta(split: str, root: Path = DATA) -> dict[str, int]:
    """name -> job seed, from ``meta/<split>.jsonl`` when it exists."""
    path = root / "meta" / f"{split}.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["name"]: int(r["seed"]) for r in rows}


def seed_from_name(name: str) -> int | None:
    """Mined negatives carry their job in the file name: ``train_negatives_s0_00093``."""
    m = re.search(r"_s(\d+)_", name)
    return int(m.group(1)) if m else None


def manifest_rows(split: str, root: Path = DATA) -> list[dict]:
    meta_seeds = seeds_from_meta(split, root)
    rows = []
    for image in sorted((root / "images" / split).glob("*.jpg")):
        name = image.stem
        label = root / "labels" / split / f"{name}.txt"
        depth = root / "depth" / split / f"{name}.png"
        seed = meta_seeds.get(name, seed_from_name(name))
        rows.append(
            {
                "name": name,
                "seed": "" if seed is None else seed,
                "image_sha256": sha256_file(image),
                "label_sha256": sha256_file(label) if label.exists() else "",
                "depth_sha256": sha256_file(depth) if depth.exists() else "",
            }
        )
    return rows


def csv_text(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def splits_on_disk() -> list[str]:
    return sorted(p.name for p in (DATA / "images").iterdir() if p.is_dir())


def version_splits(version: str) -> dict:
    """The splits a model version used, from the dataset file named in its training arguments."""
    args = yaml.safe_load((HERE / "runs" / version / "args.yaml").read_text())
    data = yaml.safe_load(Path(args["data"]).read_text())
    train = data["train"] if isinstance(data["train"], list) else [data["train"]]
    val = data["val"] if isinstance(data["val"], list) else [data["val"]]
    return {
        "dataset file": Path(args["data"]).name,
        "train": [Path(s).name for s in train],
        "val (training)": [Path(s).name for s in val],
        "val (threshold)": THRESHOLD_VALIDATION[version],
        "test": [TEST_SPLIT],
    }


def combined(fingerprints: list[tuple[str, str]]) -> str:
    return hashlib.sha256("\n".join(f"{s}:{fp}" for s, fp in fingerprints).encode()).hexdigest()


def write() -> int:
    OUT.mkdir(exist_ok=True)
    splits, rows_of = {}, {}
    for split in splits_on_disk():
        rows = manifest_rows(split)
        text = csv_text(rows)
        (OUT / f"{split}.csv").write_text(text)
        rows_of[split] = rows
        seeds = sorted({r["seed"] for r in rows if r["seed"] != ""})
        splits[split] = {
            "pictures": len(rows),
            "with depth": sum(1 for r in rows if r["depth_sha256"]),
            "job seeds": seeds,
            "fingerprint (sha256 of the csv)": hashlib.sha256(text.encode()).hexdigest(),
        }
        print(
            f"{split:20s} {len(rows):5d} pictures  seeds {seeds}  "
            f"{splits[split]['fingerprint (sha256 of the csv)'][:16]}…"
        )

    versions = {}
    for v in VERSIONS:
        if not (HERE / "runs" / v / "args.yaml").exists():
            continue
        used = version_splits(v)
        names = list(
            dict.fromkeys(used["train"] + used["val (training)"] + used["val (threshold)"] + used["test"])
        )
        fps = [(s, splits[s]["fingerprint (sha256 of the csv)"]) for s in names]
        versions[v] = {**used, "data fingerprint": combined(fps)}

    # Overlap: nothing in the test split may come from development (training or validation) data.
    dev = sorted(
        {s for u in versions.values() for s in u["train"] + u["val (training)"] + u["val (threshold)"]}
    )
    test_hashes = {r["image_sha256"] for r in rows_of[TEST_SPLIT]}
    test_seeds = set(splits[TEST_SPLIT]["job seeds"])
    shared_pictures = sorted(r["name"] for s in dev for r in rows_of[s] if r["image_sha256"] in test_hashes)
    shared_seeds = sorted(test_seeds & {x for s in dev for x in splits[s]["job seeds"]})
    overlap = {
        "development splits": dev,
        "test pictures also in development data": len(shared_pictures),
        "test job seeds also in development data": shared_seeds,
        "pass": not shared_pictures and not shared_seeds,
    }

    index = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "what": "test plan P2-1: one fingerprint per picture (manifests/<split>.csv) and per split; "
        "data/hands is not in git",
        "fingerprint rule": "split fingerprint = SHA-256 of manifests/<split>.csv; model data "
        "fingerprint = SHA-256 of "
        "the lines '<split>:<split fingerprint>' (train, then validation, then test) joined by newlines",
        "splits": splits,
        "model versions": versions,
        "overlap check (test vs development)": overlap,
        "note": "The test split has been used to measure v1 to v5 and to choose between them, so it is "
        "not sealed. "
        "The sealed test set (P2-2) comes from new job seeds and gets its own manifest.",
    }
    (OUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(
        f"overlap check: {'pass' if overlap['pass'] else 'FAIL'} "
        f"({len(shared_pictures)} shared pictures, shared seeds {shared_seeds})"
    )
    for v, u in versions.items():
        print(f"{v}: train {u['train']}  data fingerprint {u['data fingerprint'][:16]}…")
    print(f"saved {OUT.relative_to(HERE)}/ ({len(splits)} splits)")
    return 0


def check() -> int:
    bad = 0
    for split in splits_on_disk():
        saved = OUT / f"{split}.csv"
        if not saved.exists():
            print(f"{split}: no saved manifest")
            bad += 1
            continue
        bad += not compare(saved, manifest_rows(split), split)
    for saved in OUT.glob("*.csv"):
        if saved.stem not in splits_on_disk():
            print(f"{saved.stem}: in the manifests but not on disk")
            bad += 1
    if (SEALED_OUT / "sealed.csv").exists():
        bad += not compare(SEALED_OUT / "sealed.csv", manifest_rows("sealed", SEALED), "sealed")
    print("all pictures match their manifests" if not bad else f"{bad} split(s) differ")
    return 1 if bad else 0


def compare(saved: Path, rows: list[dict], label: str) -> bool:
    """Saved manifest vs the data now; prints one line, returns True when they are the same."""
    old = {r["name"]: r for r in csv.DictReader(saved.open())}
    new = {r["name"]: {k: str(v) for k, v in r.items()} for r in rows}
    missing, extra = old.keys() - new.keys(), new.keys() - old.keys()
    changed = [n for n in old.keys() & new.keys() if old[n] != new[n]]
    same = not (missing or extra or changed)
    print(
        f"{label:20s} "
        + ("same" if same else f"{len(changed)} changed, {len(missing)} missing, {len(extra)} new")
    )
    return same


def write_sealed() -> int:
    """The sealed set's manifest, in its own folder, with overlap checks against everything used so far."""
    rows = manifest_rows("sealed", SEALED)
    if not rows:
        print("no sealed pictures in data/sealed/images/sealed")
        return 1
    SEALED_OUT.mkdir(parents=True, exist_ok=True)
    text = csv_text(rows)
    (SEALED_OUT / "sealed.csv").write_text(text)
    seeds = sorted({r["seed"] for r in rows if r["seed"] != ""})
    used_hashes = {r["image_sha256"] for split in splits_on_disk() for r in manifest_rows(split)}
    shared = sum(r["image_sha256"] in used_hashes for r in rows)
    old_jobs = sorted(
        set(seeds) & (USED_JOBS | {s for split in splits_on_disk() for s in seeds_from_meta(split)})
    )
    summary = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "what": "test plan P2-2: the sealed test set; not opened, measured or trained on before the final "
        "test, and then measured once",
        "pictures": len(rows),
        "with a hand box": None,
        "job seeds": seeds,
        "fingerprint (sha256 of the csv)": hashlib.sha256(text.encode()).hexdigest(),
        "overlap check": {
            "pictures also in data/hands": shared,
            "job seeds used before (jobs 0 to 19, or any data/hands split)": old_jobs,
            "pass": shared == 0 and not old_jobs,
        },
    }
    meta = SEALED / "meta" / "sealed.jsonl"
    if meta.exists():
        boxes = [json.loads(line).get("box") for line in meta.read_text().splitlines() if line.strip()]
        summary["with a hand box"] = sum(b is not None for b in boxes)
    (SEALED_OUT / "sealed.json").write_text(json.dumps(summary, indent=1) + "\n")
    ok = summary["overlap check"]["pass"]
    print(
        f"sealed: {len(rows)} pictures, seeds {seeds}, "
        f"fingerprint {summary['fingerprint (sha256 of the csv)'][:16]}…"
    )
    print(f"overlap check: {'pass' if ok else 'FAIL'} ({shared} shared pictures, old job seeds {old_jobs})")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare the data with the saved manifests")
    ap.add_argument(
        "--sealed", action="store_true", help="write the sealed test set's manifest (data/sealed)"
    )
    a = ap.parse_args()
    sys.exit(check() if a.check else write_sealed() if a.sealed else write())
