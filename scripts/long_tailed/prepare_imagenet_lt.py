#!/usr/bin/env python3
"""
Prepare the exact ImageNet-LT dataset layout needed for the paper's protocol.

Default behavior (paper mode):
- Use ImageNet_LT_train.txt as the training pool.
- Use ImageNet_LT_test.txt as the final test split.
- Do NOT use ImageNet_LT_open.txt / ImageNet_LT_open.
- Do NOT use the official ILSVRC2012 test tar.
- Optionally skip ImageNet_LT_val.txt because the paper uses an internal 20%
  validation split sampled from ImageNet_LT_train.txt.

Input root expected:
    /YOUR_DATA_PATH/
        ImageNet_LT/
            ImageNet_LT_train.txt
            ImageNet_LT_test.txt
            ImageNet_LT_val.txt
            ImageNet_LT_open.txt
        ILSVRC2012_img_train.tar
        ILSVRC2012_img_val.tar
        ILSVRC2012_img_test.tar        # deleted immediately if present

Output root created:
    /YOUR_DATA_PATH/
        train/...                      # images referenced by train txt
        val/...                        # images referenced by test txt
        splits/
            ImageNet_LT_train.txt
            ImageNet_LT_test.txt
            ImageNet_LT_val.txt        # optional, only if INCLUDE_LT_VAL=1
        manifest.json

After successful preparation, source tar files and unused source metadata can be removed,
leaving only the prepared dataset tree under output root.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Sequence, Set, Tuple

DEFAULT_DATA_ROOT = Path("YOUR_DATA_PATH")
DEFAULT_OUTPUT_ROOT = DEFAULT_DATA_ROOT / "imagenet_lt"
COPY_BUF_SIZE = 1024 * 1024


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare the exact ImageNet-LT dataset used for the paper protocol.")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument(
        "--include-lt-val",
        action="store_true",
        help="Also keep the benchmark ImageNet_LT_val.txt split and its referenced images. Default is off because the paper uses an internal 20%% validation split from training.",
    )
    p.add_argument(
        "--delete-source-after-success",
        action="store_true",
        help="Delete source tar files and source ImageNet_LT folder after successful extraction.",
    )
    p.add_argument(
        "--keep-existing-output",
        action="store_true",
        help="Reuse an existing output directory instead of deleting it first.",
    )
    return p.parse_args()


def read_split_file(txt_path: Path) -> List[Tuple[str, int]]:
    items: List[Tuple[str, int]] = []
    with txt_path.open("r") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rel_path, label = line.rsplit(" ", 1)
                items.append((rel_path.replace("\\", "/"), int(label)))
            except ValueError as exc:
                raise ValueError(f"Could not parse line {line_no} in {txt_path}: {line!r}") from exc
    return items


class RequestIndex:
    def __init__(self) -> None:
        self.train_members: DefaultDict[str, DefaultDict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        self.val_members: DefaultDict[str, List[str]] = defaultdict(list)
        self.required_unique: Set[str] = set()
        self.row_counts: Dict[str, int] = {}


def build_requests(samples_by_split_file: Dict[str, List[Tuple[str, int]]]) -> RequestIndex:
    idx = RequestIndex()
    for split_file_name, samples in samples_by_split_file.items():
        idx.row_counts[split_file_name] = len(samples)
        for rel_path, _label in samples:
            rel_path = rel_path.strip()
            idx.required_unique.add(rel_path)
            parts = Path(rel_path).parts
            if len(parts) < 2:
                raise ValueError(f"Unexpected relative path in split file: {rel_path!r}")
            prefix = parts[0]
            base_name = Path(rel_path).name
            if prefix == "train":
                if len(parts) < 3:
                    raise ValueError(f"Train path should look like train/<wnid>/<file>, got {rel_path!r}")
                wnid = parts[1]
                idx.train_members[wnid][base_name].append(rel_path)
            elif prefix == "val":
                idx.val_members[base_name].append(rel_path)
            else:
                raise ValueError(
                    f"Unexpected path prefix {prefix!r} in {rel_path!r}. "
                    "For this paper-prep script, only train/... and val/... are expected."
                )
    return idx


def write_member_bytes(data: bytes, targets: Sequence[Path]) -> int:
    written = 0
    for dst in targets:
        ensure_dir(dst.parent)
        if dst.exists() and dst.stat().st_size > 0:
            continue
        with dst.open("wb") as f:
            f.write(data)
        written += 1
    return written


def extract_selected_train(train_tar_path: Path, train_requests: Dict[str, Dict[str, List[str]]], output_root: Path) -> Dict[str, int]:
    summary = {
        "requested_classes": len(train_requests),
        "requested_images": sum(len(v) for cls in train_requests.values() for v in cls.values()),
        "scanned_class_archives": 0,
        "matched_files": 0,
        "written_files": 0,
    }
    if not train_requests:
        return summary
    if not train_tar_path.exists():
        raise FileNotFoundError(f"Missing training tar: {train_tar_path}")

    log(f"[TRAIN] Reading {train_tar_path}")
    with tarfile.open(train_tar_path, "r:*") as outer:
        for member in outer:
            if not member.isfile() or not member.name.endswith(".tar"):
                continue
            wnid = Path(member.name).stem
            if wnid not in train_requests:
                continue
            summary["scanned_class_archives"] += 1
            needed = train_requests[wnid]
            nested = outer.extractfile(member)
            if nested is None:
                raise RuntimeError(f"Could not read nested archive for {member.name}")

            log(f"[TRAIN] Extracting class {wnid} ({sum(len(v) for v in needed.values())} requested)")
            with tarfile.open(fileobj=nested, mode="r|*") as inner:
                for inner_member in inner:
                    if not inner_member.isfile():
                        continue
                    base_name = Path(inner_member.name).name
                    rel_targets = needed.get(base_name)
                    if not rel_targets:
                        continue
                    fh = inner.extractfile(inner_member)
                    if fh is None:
                        continue
                    data = fh.read()
                    summary["matched_files"] += len(rel_targets)
                    targets = [output_root / rel for rel in rel_targets]
                    summary["written_files"] += write_member_bytes(data, targets)
    return summary


def extract_selected_val(val_tar_path: Path, val_requests: Dict[str, List[str]], output_root: Path) -> Dict[str, int]:
    summary = {
        "requested_images": sum(len(v) for v in val_requests.values()),
        "scanned_members": 0,
        "matched_files": 0,
        "written_files": 0,
    }
    if not val_requests:
        return summary
    if not val_tar_path.exists():
        raise FileNotFoundError(f"Missing validation tar: {val_tar_path}")

    log(f"[VAL/TEST SOURCE] Reading {val_tar_path}")
    with tarfile.open(val_tar_path, "r:*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            summary["scanned_members"] += 1
            base_name = Path(member.name).name
            rel_targets = val_requests.get(base_name)
            if not rel_targets:
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            data = fh.read()
            summary["matched_files"] += len(rel_targets)
            targets = [output_root / rel for rel in rel_targets]
            summary["written_files"] += write_member_bytes(data, targets)
    return summary


def count_missing(root: Path, rels: Iterable[str]) -> List[str]:
    missing: List[str] = []
    for rel in sorted(set(rels)):
        if not (root / rel).exists():
            missing.append(rel)
    return missing


def maybe_delete(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def copy_split_files(lt_dir: Path, splits_root: Path, include_lt_val: bool) -> List[str]:
    copied: List[str] = []
    needed = ["ImageNet_LT_train.txt", "ImageNet_LT_test.txt"]
    if include_lt_val:
        needed.append("ImageNet_LT_val.txt")
    for name in needed:
        src = lt_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Required split file not found: {src}")
        dst = splits_root / name
        shutil.copy2(src, dst)
        copied.append(name)
    return copied


def main() -> int:
    args = parse_args()

    data_root = args.data_root.expanduser().resolve()
    lt_dir = data_root / "ImageNet_LT"
    output_root = args.output_root.expanduser().resolve()
    splits_root = output_root / "splits"
    manifest_path = output_root / "manifest.json"

    train_tar = data_root / "ILSVRC2012_img_train.tar"
    val_tar = data_root / "ILSVRC2012_img_val.tar"
    test_tar_candidates = [
        data_root / "ILSVRC2012_img_test.tar",
        data_root / "ILSVRC2012_img_test_v10102019.tar",
    ]

    log(f"[DATA ROOT]   {data_root}")
    log(f"[LT DIR]      {lt_dir}")
    log(f"[OUTPUT ROOT] {output_root}")
    log(f"[MODE]        include_lt_val={args.include_lt_val}")

    if not data_root.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")
    if not lt_dir.exists():
        raise FileNotFoundError(f"ImageNet_LT folder not found: {lt_dir}")
    if not train_tar.exists():
        raise FileNotFoundError(f"Missing {train_tar}")
    if not val_tar.exists():
        raise FileNotFoundError(f"Missing {val_tar}")

    # User explicitly asked to remove the official test tar first.
    deleted_test_tars: List[str] = []
    for test_tar in test_tar_candidates:
        if test_tar.exists():
            log(f"[CLEANUP-FIRST] Deleting unused official test tar: {test_tar}")
            test_tar.unlink()
            deleted_test_tars.append(str(test_tar))

    if output_root.exists() and not args.keep_existing_output:
        log(f"[RESET] Removing old output directory: {output_root}")
        shutil.rmtree(output_root)

    ensure_dir(output_root)
    ensure_dir(splits_root)

    copied_splits = copy_split_files(lt_dir, splits_root, args.include_lt_val)

    samples_by_split: Dict[str, List[Tuple[str, int]]] = {}
    samples_by_split["ImageNet_LT_train.txt"] = read_split_file(lt_dir / "ImageNet_LT_train.txt")
    samples_by_split["ImageNet_LT_test.txt"] = read_split_file(lt_dir / "ImageNet_LT_test.txt")
    if args.include_lt_val:
        samples_by_split["ImageNet_LT_val.txt"] = read_split_file(lt_dir / "ImageNet_LT_val.txt")

    req = build_requests(samples_by_split)

    log(
        "[REQUESTS] "
        f"train={sum(len(v) for cls in req.train_members.values() for v in cls.values())}, "
        f"val-archive-backed={sum(len(v) for v in req.val_members.values())}, "
        f"unique={len(req.required_unique)}"
    )

    summary: Dict[str, Dict[str, int]] = {}
    summary["train"] = extract_selected_train(train_tar, req.train_members, output_root)
    summary["val_tar"] = extract_selected_val(val_tar, req.val_members, output_root)

    missing = count_missing(output_root, req.required_unique)
    if missing:
        manifest = {
            "status": "incomplete",
            "data_root": str(data_root),
            "output_root": str(output_root),
            "copied_splits": copied_splits,
            "row_counts": req.row_counts,
            "deleted_test_tars_at_start": deleted_test_tars,
            "summary": summary,
            "missing_count": len(missing),
            "missing_examples": missing[:200],
        }
        with manifest_path.open("w") as f:
            json.dump(manifest, f, indent=2)
        log(f"[ERROR] Missing {len(missing)} files after extraction. See {manifest_path}")
        return 2

    internal_val_note = (
        "Paper protocol: sample 20% of ImageNet_LT_train.txt as the validation split during training; "
        "ImageNet_LT_val.txt is not used unless include_lt_val=True."
    )

    manifest = {
        "status": "ok",
        "data_root": str(data_root),
        "output_root": str(output_root),
        "prepared_image_root": str(output_root),
        "prepared_splits_root": str(splits_root),
        "copied_splits": copied_splits,
        "row_counts": req.row_counts,
        "unique_required_images": len(req.required_unique),
        "deleted_test_tars_at_start": deleted_test_tars,
        "summary": summary,
        "protocol_note": internal_val_note,
    }
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)

    if args.delete_source_after_success:
        log("[CLEANUP] Deleting source train/val tar files.")
        maybe_delete(train_tar)
        maybe_delete(val_tar)

        log("[CLEANUP] Removing original ImageNet_LT source folder after copying needed split files.")
        maybe_delete(lt_dir)

    log("\nDone.")
    log(f"Prepared dataset root : {output_root}")
    log(f"Prepared splits root  : {splits_root}")
    log(f"Manifest             : {manifest_path}")
    log("Use this dataset root in training code:")
    log(f"  imagenet_root = {output_root}")
    log(f"  train txt     = {splits_root / 'ImageNet_LT_train.txt'}")
    log(f"  test txt      = {splits_root / 'ImageNet_LT_test.txt'}")
    if args.include_lt_val:
        log(f"  lt val txt    = {splits_root / 'ImageNet_LT_val.txt'}")
    else:
        log("  validation    = sample 20% from train txt during training")
    return 0


if __name__ == "__main__":
    sys.exit(main())
