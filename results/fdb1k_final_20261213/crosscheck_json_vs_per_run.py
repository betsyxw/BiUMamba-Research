#!/usr/bin/env python3
"""Cross-check: every val Dice in data/ch6_results.json equals the best-validation Dice in the run's own training_summary.json
(files copied into this repo). Only runs whose summaries are in this repo can be checked (job id found in a folder name)."""
import json, glob, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
J = json.load(open(HERE / "data" / "ch6_results.json"))
summ = {}
for p in glob.glob(str(HERE.parent / "**" / "training_summary.json"), recursive=True):
    m = re.search(r"(?:job|_)(\d{6,7})(?:/|$)", str(Path(p).parent.parent) + "/") or re.search(r"(\d{6,7})", p)
    for part in Path(p).parts:
        mm = re.search(r"(\d{6,7})$", part)
        if mm: summ[int(mm.group(1))] = p
KEYS = ["best_validation_dice", "best_validation_lesion_positive_dice", "best_validation_macro_dice", "best_validation_mean_dice"]
ok = bad = miss = 0
def walk(d, path=""):
    if isinstance(d, dict):
        if "job" in d and "val_dice" in d:
            yield path, d
        else:
            for k, v in d.items():
                yield from walk(v, path + "/" + str(k))
for path, rec in walk(J):
    p = summ.get(rec["job"])
    if not p:
        miss += 1; print("NO_LOCAL_SUMMARY", path, rec["job"]); continue
    s = json.load(open(p))
    v = next((s[k] for k in KEYS if k in s), None)
    if v is None:
        print("NO_KEY", path, rec["job"], [k for k in s if "dice" in k.lower()]); miss += 1; continue
    if abs(v - rec["val_dice"]) < 1e-9:
        ok += 1
    else:
        bad += 1; print("MISMATCH", path, rec["job"], v, rec["val_dice"])
print("checked_ok", ok, "mismatch", bad, "not_checkable", miss)

