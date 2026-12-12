"""FLEURS Bengali test split (google/fleurs, config bn_in, CC BY 4.0) -> $DATA_ROOT/fleurs/fleurs_test.jsonl + WAVs.

920 recordings of 349 sentences (3.43 h, 16 kHz mono, the dataset's 32-bit float WAVs kept as they are).
Reference = the dataset's `transcription` column: FLEURS's own normalised transcript (no punctuation, lower case; it
writes some numbers as ASCII digits where `raw_transcription` has Bengali digits). The scorer's normaliser (bnnorm)
is applied on top, as for every set. `raw_transcription` is kept in the manifest for reference.
Also writes fleurs_test_nodigit.jsonl: the 733 recordings whose normalised reference has no digit. A model that
writes numbers as words cannot match a digit reference, so this subset is reported next to the full split (it is the
FLEURS subset of the earlier bengali-asr-benchmark tables).
Every id, audio sha256 and reference is checked against data/manifests/fleurs_bn_in_test.jsonl.
    python data/build/build_fleurs.py [--revision REV]"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tarfile
from pathlib import Path

import soundfile as sf
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, data_root, ref_sha1  # noqa: E402

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FROZEN = REPO / "data" / "manifests" / "fleurs_bn_in_test.jsonl"
DIGIT = re.compile(r"[0-9০-৯]")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--revision", default=REVISION)
    a = ap.parse_args()
    from bnnorm import normalize
    out = data_root() / "fleurs"; aud = out / "audio"; aud.mkdir(parents=True, exist_ok=True)
    tsv = hf_hub_download("google/fleurs", "data/bn_in/test.tsv", repo_type="dataset", revision=a.revision,
                          local_dir=str(out / "_raw"))
    tgz = hf_hub_download("google/fleurs", "data/bn_in/audio/test.tar.gz", repo_type="dataset", revision=a.revision,
                          local_dir=str(out / "_raw"))
    with tarfile.open(tgz) as t:
        for m in t.getmembers():
            if m.isfile() and m.name.endswith(".wav") and not (aud / os.path.basename(m.name)).exists():
                with t.extractfile(m) as src, open(aud / (os.path.basename(m.name) + ".tmp"), "wb") as dst:
                    dst.write(src.read())
                os.replace(aud / (os.path.basename(m.name) + ".tmp"), aud / os.path.basename(m.name))
    csv.field_size_limit(10 ** 8)
    fz = {r["id"]: r for r in map(json.loads, open(FROZEN, encoding="utf-8"))}
    rows = []
    with open(tsv, encoding="utf-8") as f:
        for c in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            p = aud / c[1]
            info = sf.info(str(p))
            rows.append({"id": "fleurs/" + Path(c[1]).stem, "audio_filepath": str(p), "text": c[3],
                         "raw_transcription": c[2], "duration": round(info.frames / info.samplerate, 4),
                         "stratum": "fleurs_bn_in_test", "speaker": None, "sentence_id": c[0],
                         "gender": c[6] if len(c) > 6 else None, "sha256": sha256_file(p)})
    have = {r["id"]: r for r in rows}
    missing = sorted(set(fz) - set(have)); extra = sorted(set(have) - set(fz))
    bad_ref = [k for k in fz if k in have and ref_sha1(have[k]["text"]) != fz[k]["ref_norm_sha1"]]
    bad_audio = [k for k in fz if k in have and have[k]["sha256"] != fz[k]["sha256"]]
    print(f"fleurs: {len(have)} built, {len(fz)} frozen, missing {len(missing)}, extra {len(extra)}, "
          f"reference mismatches {len(bad_ref)}, audio mismatches {len(bad_audio)}")
    keep = [have[k] for k in sorted(fz) if k in have]
    nod = [r for r in keep if not DIGIT.search(normalize(r["text"]))]
    for name, rs in (("fleurs_test.jsonl", keep), ("fleurs_test_nodigit.jsonl", nod)):
        with open(out / name, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
    print(f"wrote {out / 'fleurs_test.jsonl'} ({len(keep)}) and fleurs_test_nodigit.jsonl ({len(nod)}; frozen "
          f"{sum(not r['digits'] for r in fz.values())})")
    return 0 if not missing and not bad_ref and not bad_audio else 1


if __name__ == "__main__":
    sys.exit(main())
