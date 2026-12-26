"""One-way progression from offline inspection to scored, immutable values."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from coalpha.micro_panel import require
from coalpha.state import digest, file_hash, freeze, lock, read

from .mine import contract, generate, historical
from .panel import END, KEYS, ROOT, START, WORK
from .score import freeze_results, independent, legacy


def publish(target, frozen):
    require(
        target
        and target.is_absolute()
        and not target.resolve().is_relative_to(ROOT)
        and not target.exists()
        and not target.is_symlink(),
        "A new directory outside the repository is required",
    )
    rows = frozen["factors"]
    require(
        len(rows) > 0 and len({r["short_id"] for r in rows}) == len(rows),
        "Missing or duplicated export IDs",
    )
    require(
        frozen["seal"] == read(WORK / "validation_seal.json")
        and frozen["seal"]["protocol"] == digest(contract()),
        "Invalid validation seal",
    )
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "payload"
        stage.mkdir(mode=0o700)
        previous = set()
        for index, row in enumerate(rows):
            if index == 0:
                prior, src = historical()
                require(
                    row["origin"] == "historical_reassessment"
                    and all(row[k] == v for k, v in prior.items()),
                    "Changed historical comparator",
                )
            else:
                require(
                    row["origin"] == "simple_head"
                    and row["decision"] == "ADMITTED"
                    and row["train"]["status"] == row["validation"]["status"] == "PASS"
                    and set(row["correlations"]) == previous
                    and independent(row["correlations"])
                    and row["definition_hash"] in frozen["seal"]["definitions"],
                    "Unapproved proposal",
                )
                src = WORK / "values" / row["file"]
            previous.add(row["id"])
            name = row["short_id"] + ".parquet"
            require(
                row["short_id"] == row["id"][:8]
                and row["file"] == name
                and Path(name).name == name
                and src.is_file()
                and not src.is_symlink()
                and row["oriented"] is True
                and row["expected_sign"] in (-1, 1)
                and row["sha256"] == file_hash(src),
                "Invalid source",
            )
            dst = stage / name
            shutil.copyfile(src, dst)
            frame = pd.read_parquet(dst)
            require(
                frame.columns.tolist() == KEYS + ["value"]
                and len(frame) == row["rows"]
                and not frame.duplicated(KEYS).any()
                and not frame[KEYS].isna().any().any()
                and frame.date.between(START, END).all()
                and file_hash(dst) == row["sha256"],
                "Invalid exported values",
            )
            dst.chmod(0o444)
        manifest = stage / "manifest.json"
        freeze(manifest, {"columns": KEYS + ["value"], "factors": rows})
        manifest.chmod(0o444)
        require(not target.exists() and not target.is_symlink(), "Destination changed")
        os.rename(stage, target)
        target.chmod(0o555)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "legacy", "generate", "freeze", "export"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with lock(WORK / "run.lock"):
        if args.mode == "legacy":
            row, _ = legacy()
            freeze(WORK / "legacy.json", row)
            print(row["short_id"], row["new_universe"])
        elif args.mode == "freeze":
            snapshot = freeze_results()
            print("Selected", [r["short_id"] for r in snapshot["factors"]])
        elif args.mode == "export":
            publish(args.output, read(WORK / "frozen.json"))
        else:
            generate(offline=args.mode == "check")


if __name__ == "__main__":
    main()
