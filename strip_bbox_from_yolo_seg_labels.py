#!/usr/bin/env python3
"""
strip_bbox_from_yolo_seg_labels.py

Fix YOLOv8/YOLO11-seg label files that mistakenly include a YOLO box tuple
`xc yc w h` immediately after the class id before polygon coordinates.

For each line, this script (by default) will:
- If the line has >= 10 numeric tokens AFTER the class id (i.e., 4 bbox numbers + >=6 polygon numbers),
  it will DROP the first 4 numbers and keep the rest as polygon (x1 y1 x2 y2 ...).
- If the line has 6–8 numbers after the class id, it will assume the line is already a valid polygon
  and leave it unchanged (unless --force is used, which drops the first 4 regardless).
- Validates that resulting polygon has an even count of coords and at least 3 points (>= 6 numbers).
- Optionally checks that all coords are in [0, 1] and warns if not.

Outputs in-place by default, with a mirrored backup directory unless --no-backup is passed.
You can also write to a separate output directory via --out-dir (no in-place edits then).

Usage examples:
  # In-place fix with backup (recommended first run)
  python strip_bbox_from_yolo_seg_labels.py --labels-dir path/to/labels

  # Dry-run to see what would change
  python strip_bbox_from_yolo_seg_labels.py --labels-dir path/to/labels --dry-run

  # Force drop-first-4 even when lines look like polygon-only
  python strip_bbox_from_yolo_seg_labels.py --labels-dir path/to/labels --force

  # Write fixed files to a new directory (no in-place modification)
  python strip_bbox_from_yolo_seg_labels.py --labels-dir path/to/labels --out-dir path/to/fixed_labels --no-backup

"""

from __future__ import annotations
import argparse
import shutil
from pathlib import Path
from typing import List, Tuple
from tqdm import tqdm

def find_backup_dir(base: Path, preferred_name: str = "labels_backup") -> Path:
    """Return a non-clobbering backup dir path under base.parent (labels and backup as siblings)."""
    parent = base.parent
    candidate = parent / preferred_name
    if not candidate.exists():
        return candidate
    # add numeric suffix
    i = 1
    while True:
        c = parent / f"{preferred_name}_{i}"
        if not c.exists():
            return c
        i += 1

def validate_polygon(tokens_after_class: List[str]) -> Tuple[bool, str]:
    """
    Validate a polygon represented as flat x y x y ... (strings).

    Returns (ok, msg). ok False includes a human msg.
    """
    n = len(tokens_after_class)
    if n < 6:
        return False, f"needs >= 6 coords, got {n}"
    if n % 2 != 0:
        return False, f"needs even number of coords, got {n}"
    try:
        vals = list(map(float, tokens_after_class))
    except Exception as e:
        return False, f"non-numeric value: {e}"
    # range check (warn only; not hard fail)
    out_of_range = [v for v in vals if not (0.0 <= v <= 1.0)]
    if out_of_range:
        return True, f"WARNING: {len(out_of_range)} coords outside [0,1]"
    return True, ""

def process_line(line: str, force: bool=False) -> Tuple[str, bool, str]:
    """
    Process a single label line.
    Returns (new_line, changed, warn_msg).

    Heuristics:
    - If tokens after class id >= 10 -> assume bbox+poly; drop first 4 tokens.
    - If 6–8 tokens after class id -> assume polygon already; keep unless --force.
    - If --force, drop first 4 (if there are at least 4) regardless.
    """
    s = line.strip()
    if not s or s.startswith("#"):
        return line, False, ""
    parts = s.split()
    if len(parts) < 2:
        return line, False, "line has no coordinates"
    cls = parts[0]
    coords = parts[1:]

    # Decide whether to drop first 4
    drop = False
    if force and len(coords) >= 4:
        drop = True
    elif len(coords) >= 10:
        drop = True
    else:
        drop = False

    new_coords = coords
    changed = False
    reason = ""
    if drop:
        new_coords = coords[4:]
        changed = True

    ok, msg = validate_polygon(new_coords)
    if not ok:
        # If invalid after drop and we changed it, fall back to original and report
        if changed:
            ok2, msg2 = validate_polygon(coords)
            if ok2:
                # revert to original
                new_coords = coords
                changed = False
                reason = f"DROP aborted (kept original): {msg}"
            else:
                reason = f"Invalid polygon after drop and original invalid too: dropped_msg={msg}, original_msg={msg2}"
        else:
            reason = f"Invalid polygon: {msg}"
    else:
        reason = msg  # could be a warning

    new_line = cls + (" " + " ".join(new_coords) if new_coords else "") + "\n"
    return new_line, changed, reason

def main():
    ap = argparse.ArgumentParser(description="Fix YOLO-seg label files that include bbox ahead of polygon.")
    ap.add_argument("--labels-dir", type=Path, required=True, help="Path to labels directory (will be scanned recursively).")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional output directory; if omitted, files are edited in-place.")
    ap.add_argument("--no-backup", action="store_true", help="Do not create a backup directory when editing in-place.")
    ap.add_argument("--force", action="store_true", help="Always drop the first 4 numbers after class id when possible.")
    ap.add_argument("--dry-run", action="store_true", help="Do not write files; just print a report.")
    args = ap.parse_args()

    labels_dir: Path = args.labels_dir
    out_dir: Path | None = args.out_dir
    force: bool = args.force
    dry_run: bool = args.dry_run
    make_backup: bool = (out_dir is None) and (not args.no_backup)

    if not labels_dir.exists() or not labels_dir.is_dir():
        raise SystemExit(f"Labels dir not found or not a directory: {labels_dir}")

    # Prepare backup directory if in-place
    backup_root: Path | None = None
    if out_dir is None and make_backup:
        backup_root = find_backup_dir(labels_dir, preferred_name="labels_backup")
        backup_root.mkdir(parents=True, exist_ok=False)
        print(f"[i] Backup directory: {backup_root}")

    # Prepare out_dir if specified
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(labels_dir.rglob("*.txt"))
    if not txt_files:
        print(f"[!] No .txt files found under {labels_dir}")
        return

    total_files = 0
    total_lines = 0
    total_changed_files = 0
    total_changed_lines = 0
    warnings = []

    for f in tqdm(txt_files, total=len(txt_files)):
        rel = f.relative_to(labels_dir)
        out_path = (out_dir / rel) if out_dir is not None else f
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # backup file if in-place
        if out_dir is None and make_backup and backup_root is not None:
            backup_path = backup_root / rel
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, backup_path)

        # read/process
        lines = f.read_text(encoding="utf-8", errors="ignore").splitlines(True)
        changed_any = False
        new_lines: List[str] = []
        for idx, ln in enumerate(lines, start=1):
            new_ln, changed, msg = process_line(ln, force=force)
            new_lines.append(new_ln)
            total_lines += 1
            if changed:
                total_changed_lines += 1
                changed_any = True
            if msg:
                warnings.append((str(f), idx, msg))

        total_files += 1
        if changed_any:
            total_changed_files += 1

        # write unless dry-run
        if not dry_run:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text("".join(new_lines), encoding="utf-8")

    print("\n=== Summary ===")
    print(f"Files scanned : {total_files}")
    print(f"Lines scanned : {total_lines}")
    print(f"Files changed : {total_changed_files}")
    print(f"Lines changed : {total_changed_lines}")
    if warnings:
        print(f"\nWarnings / Notes ({len(warnings)}):")
        for f, ln, msg in warnings[:200]:
            print(f"- {f}:{ln} -> {msg}")
        if len(warnings) > 200:
            print(f"... {len(warnings)-200} more warnings suppressed ...")

if __name__ == "__main__":
    main()
