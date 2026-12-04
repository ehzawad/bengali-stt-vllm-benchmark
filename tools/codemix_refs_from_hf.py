"""Recompute the published code-mixed WER / CER from public data: fetch the references of the two code-mixed sets from
the Hugging Face test-set dataset, check each one against the pinned ref_norm_sha1, and write a copy of
results/per_utterance/{cm_spring,cm_mucs_blind} with the reference text filled in.
    pip install pyarrow fsspec aiohttp          # CPU only; reads just the id / reference columns (a few MB)
    python tools/codemix_refs_from_hf.py --out /tmp/cm_refs
    cd bench && python score_accuracy.py --dir /tmp/cm_refs --out cm.json --check ../results/xarch/XAB_SCORES.json
score_accuracy.py then recomputes every utterance's error counts from the reference text, asserts that they equal the
shipped counts, and compares WER / CER and the paired intervals with the published numbers.
Dataset: ehzawad/bengali-stt-benchmark-testsets, configs codemix_spring (CC BY 4.0, SPRING Lab, IIT Madras) and
codemix_lectures_mucs (CC BY-SA 4.0, MUCS 2021 / OpenSLR 104); column `reference` = the original transcript with its
Latin-script English words written in Bengali script (the published references), `transcript_original` = source text."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
from bnnorm import normalize  # noqa: E402

BASE = "https://huggingface.co/datasets/ehzawad/bengali-stt-benchmark-testsets/resolve/{rev}/"
SETS = {"cm_spring": ["codemix_spring/test-00000-of-00001.parquet"],
        "cm_mucs_blind": ["codemix_lectures_mucs/test-00000-of-00002.parquet",
                          "codemix_lectures_mucs/test-00001-of-00002.parquet"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision", default="main")
    a = ap.parse_args()
    import fsspec
    import pyarrow.parquet as pq
    fs = fsspec.filesystem("http")
    bad_total = 0
    for setname, files in SETS.items():
        hf = {}
        for f in files:
            with fs.open(BASE.format(rev=a.revision) + f, block_size=1 << 20) as fh:
                for r in pq.read_table(fh, columns=["id", "reference"]).to_pylist():
                    hf[r["id"]] = r["reference"]
        src, dst = REPO / "results" / "per_utterance" / setname, Path(a.out) / setname
        shutil.copytree(src, dst, dirs_exist_ok=True)
        refs = [json.loads(line) for line in open(src / "refs.jsonl", encoding="utf-8")]
        missing = [r["id"] for r in refs if r["id"] not in hf]
        bad = [r["id"] for r in refs if r["id"] in hf
               and hashlib.sha1(normalize(hf[r["id"]]).encode()).hexdigest() != r["ref_norm_sha1"]]
        for r in refs:
            r["ref"] = hf.get(r["id"])
        with open(dst / "refs.jsonl", "w", encoding="utf-8") as fo:
            fo.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in refs)
        print(f"{setname}: {len(refs)} ids, {len(hf)} dataset rows, {len(missing)} missing, {len(bad)} sha1 mismatches")
        bad_total += len(missing) + len(bad)
    print("REFS:", "all references match the pinned hashes" if not bad_total else f"{bad_total} problems")
    return 1 if bad_total else 0


if __name__ == "__main__":
    sys.exit(main())
