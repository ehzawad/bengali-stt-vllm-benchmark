"""Shared helpers for the test-set builders: frozen id lists, reference checks, manifest writing."""
import hashlib
import json
import os
import sys
import unicodedata
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bench"))
from bnnorm import normalize  # noqa: E402

PER_UTT = REPO / "results" / "per_utterance"


def frozen(setname):
    """id -> frozen row (stratum, speaker label, ref_norm_sha1, ...) from results/per_utterance/<set>/refs.jsonl"""
    return {r["id"]: r for r in map(json.loads, open(PER_UTT / setname / "refs.jsonl", encoding="utf-8"))}


def ref_sha1(text):
    return hashlib.sha1(normalize(text).encode("utf-8")).hexdigest()


def check_and_write(setname, rows, out_path):
    """rows: dicts with id, audio_filepath, text, duration. Adds the frozen stratum + speaker label, checks every
    reference against the frozen sha1, refuses missing / extra ids, writes jsonl."""
    fz = frozen(setname)
    have = {r["id"]: r for r in rows}
    missing = sorted(set(fz) - set(have)); extra = sorted(set(have) - set(fz))
    bad = [k for k in fz if k in have and ref_sha1(have[k]["text"]) != fz[k]["ref_norm_sha1"]]
    print(f"{setname}: {len(have)} built, {len(fz)} frozen, missing {len(missing)}, extra {len(extra)} (dropped), "
          f"reference mismatches {len(bad)}")
    if missing[:3] or bad[:3]:
        print("  e.g. missing", missing[:3], "mismatch", bad[:3])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for k in sorted(fz):
            if k in have:
                r = dict(have[k], stratum=fz[k]["stratum"], speaker=fz[k]["speaker"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return 0 if not missing and not bad else 1


def data_root():
    d = os.environ.get("DATA_ROOT")
    if not d:
        raise SystemExit("set DATA_ROOT (source bench/config.env)")
    return Path(d)
