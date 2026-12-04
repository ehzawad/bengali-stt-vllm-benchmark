"""Code-mixed test sets -> $DATA_ROOT/codemix/{cm_spring,cm_mucs_blind}.jsonl + 16 kHz FLAC.

  cm_spring          1,301 SPRING-INX Bengali R1/R2 utterances with English words. Audio from the Hugging Face
                     parquet shards SPRINGLab/SPRING_INX_Bengali_R1 / _R2, matched by utterance id
                     (data/manifests/cm_spring_sources.jsonl).
  cm_mucs_blind      2,618 segments of the MUCS 2021 Bengali-English blind test (OpenSLR 104, CC BY-SA 4.0), cut from the
                     recordings with the official segments file.
IMPORTANT: the published references of both sets are the original transcripts with their Latin-script English words
transliterated into Bengali script by our own conversion step. This builder writes the ORIGINAL transcripts (field
text_original, also used as "text" so the decoders run), so WER against them is not comparable with the published
numbers. The published references are in the Hugging Face dataset ehzawad/bengali-stt-benchmark-testsets (configs
codemix_spring, CC BY 4.0, and codemix_lectures_mucs, CC BY-SA 4.0, column "reference", same ids; the dataset also
ships the audio). tools/codemix_refs_from_hf.py fetches them and checks them against the pinned hashes;
bench/compare_hyps.py compares your hypotheses with the shipped published ones without any reference.
    python data/build/build_codemix.py [--only spring|mucs] [--mucs-url URL]"""
import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, data_root, frozen  # noqa: E402

MUCS_URL = "https://www.openslr.org/resources/104/subtask2_blindtest_wReadme.tar.gz"


def write(rows, setname, out):
    fz = frozen(setname)
    have = {r["id"]: r for r in rows}
    miss = sorted(set(fz) - set(have))
    print(f"{setname}: {len(set(have) & set(fz))} of {len(fz)} frozen ids built, missing {len(miss)}", miss[:3])
    with open(out, "w", encoding="utf-8") as f:
        for k in sorted(fz):
            if k in have:
                f.write(json.dumps(dict(have[k], stratum=fz[k]["stratum"], speaker=fz[k]["speaker"]), ensure_ascii=False) + "\n")
    return 1 if miss else 0


def spring(out):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    src = [json.loads(l) for l in open(REPO / "data/manifests/cm_spring_sources.jsonl", encoding="utf-8")]
    want = {}
    for r in src:
        want.setdefault((r["orig_repo"], r["orig_file"]), {})[r["utterance_id"]] = r
    rows = []
    (out / "audio_spring").mkdir(parents=True, exist_ok=True)
    for (repo, fn), by_utt in sorted(want.items()):
        p = hf_hub_download(repo, fn, repo_type="dataset", local_dir=str(out / "_raw"))
        t = pq.read_table(p).to_pylist()
        for r in t:
            u = r.get("utterance_id") or os.path.splitext(os.path.basename((r.get("audio") or {}).get("path") or ""))[0]
            if u not in by_utt:
                continue
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            x = x.mean(1)
            assert sr == 16000, (u, sr)
            meta = by_utt[u]
            fp = out / "audio_spring" / f"{meta['id'].split('/', 1)[1]}.flac"
            sf.write(str(fp), x, 16000, subtype="PCM_16")
            rows.append({"id": meta["id"], "audio_filepath": str(fp), "duration": round(len(x) / 16000, 3),
                         "text": r["text"], "text_original": r["text"], "utterance_id": u})
        os.remove(p)
    return write(rows, "cm_spring", out / "cm_spring.jsonl")


def mucs(out, url):
    arc = out / "_raw" / "subtask2_blindtest_wReadme.tar.gz"
    arc.parent.mkdir(parents=True, exist_ok=True)
    if not arc.exists():
        subprocess.run(["wget", "-q", "-c", "-O", str(arc), url], check=True)
    x_dir = out / "_raw" / "mucs_blind"
    if not x_dir.exists():
        with tarfile.open(arc) as tf:
            tf.extractall(x_dir)
    B = next(x_dir.rglob("bengali/files")).parent
    text = dict(l.rstrip("\n").split(" ", 1) for l in open(B / "files/text", encoding="utf-8"))
    segs = [l.split() for l in open(B / "files/segments")]
    (out / "audio_mucs").mkdir(parents=True, exist_ok=True)
    rows, cache = [], {}
    for u, rec, s, e in segs:
        if rec not in cache:
            x, sr = sf.read(str(B / f"{rec}.wav"), dtype="float32", always_2d=True)
            x = x.mean(1)
            if sr != 16000:
                import torch, torchaudio
                x = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000).numpy()
            cache = {rec: x}
        x = cache[rec]
        a, b = int(float(s) * 16000), int(float(e) * 16000)
        fp = out / "audio_mucs" / f"{u}.flac"
        sf.write(str(fp), x[a:b], 16000, subtype="PCM_16")
        rows.append({"id": "openslr104_blind/" + u, "audio_filepath": str(fp), "duration": round((b - a) / 16000, 3),
                     "text": text[u], "text_original": text[u]})
    return write(rows, "cm_mucs_blind", out / "cm_mucs_blind.jsonl")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--mucs-url", default=MUCS_URL)
    a = ap.parse_args()
    out = data_root() / "codemix"; out.mkdir(parents=True, exist_ok=True)
    rc = 0
    if a.only in ("", "spring"):
        rc |= spring(out)
    if a.only in ("", "mucs"):
        rc |= mucs(out, a.mucs_url)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
