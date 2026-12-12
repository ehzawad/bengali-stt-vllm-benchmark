"""Code-mixed test sets -> $DATA_ROOT/codemix/{cm_spring,cm_mucs_blind}.jsonl + 16 kHz FLAC.

  cm_spring          1,301 SPRING-INX Bengali R1/R2 utterances with English words. Ids, audio and original
                     transcripts from the test-set dataset ehzawad/bengali-stt-benchmark-testsets (config
                     codemix_spring, pinned revision below), sample-exact (pcm_sha256 checked);
                     data/manifests/cm_spring_sources.jsonl gives each id's SPRING-INX utterance id.
  cm_mucs_blind      2,618 segments of the MUCS 2021 Bengali-English blind test (OpenSLR 104, CC BY-SA 4.0), cut from the
                     recordings with the official segments file.
IMPORTANT: the published references of both sets are the original transcripts with their Latin-script English words
transliterated into Bengali script by our own conversion step. This builder writes the ORIGINAL transcripts (for
cm_spring the dataset's transcript_original column; field text_original, also used as "text" so the decoders run), so
WER against them is not comparable with the published numbers. The published references are in the Hugging Face
dataset ehzawad/bengali-stt-benchmark-testsets (configs codemix_spring, CC BY 4.0, and codemix_lectures_mucs,
CC BY-SA 4.0, column "reference", same ids; the dataset also ships the audio). tools/codemix_refs_from_hf.py fetches
them and checks them against the pinned hashes;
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
TESTSETS = ("ehzawad/bengali-stt-benchmark-testsets", "8e0950a70fb40253826bfe24bb7095b5009d9240")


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
    import hashlib
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    src = {r["id"]: r for r in map(json.loads, open(REPO / "data/manifests/cm_spring_sources.jsonl", encoding="utf-8"))}
    files = sorted(f for f in HfApi().list_repo_files(TESTSETS[0], repo_type="dataset", revision=TESTSETS[1])
                   if f.startswith("codemix_spring/") and f.endswith(".parquet"))
    rows = []
    (out / "audio_spring").mkdir(parents=True, exist_ok=True)
    for fn in files:
        p = hf_hub_download(TESTSETS[0], fn, repo_type="dataset", revision=TESTSETS[1], local_dir=str(out / "_raw"))
        cols = ["id", "audio", "transcript_original", "source_id", "pcm_sha256"]
        for r in pq.read_table(p, columns=cols).to_pylist():
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="int16", always_2d=True)
            assert sr == 16000 and x.shape[1] == 1, (r["id"], sr, x.shape)
            x = np.ascontiguousarray(x[:, 0])
            assert hashlib.sha256(x.astype("<i2").tobytes()).hexdigest() == r["pcm_sha256"], r["id"]
            assert src[r["id"]]["utterance_id"] == r["source_id"], r["id"]
            fp = out / "audio_spring" / f"{r['id'].split('/', 1)[1]}.flac"
            sf.write(str(fp), x, 16000, subtype="PCM_16")
            rows.append({"id": r["id"], "audio_filepath": str(fp), "duration": round(len(x) / 16000, 3),
                         "text": r["transcript_original"], "text_original": r["transcript_original"],
                         "utterance_id": r["source_id"]})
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
