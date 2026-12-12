"""Google Simple Voice Questions (google/svq, CC BY 4.0), Bengali test units -> $DATA_ROOT/svq/svq_<unit>.jsonl + FLAC.
Units: bn_bd clean / background_speech / media_noise / traffic_noise and bn_in clean (5,300 clips, 9.5 h).
Audio: the parquet waveform bytes, mono, resampled to 16 kHz with soxr HQ if needed, written as 16-bit FLAC.
Reference = the dataset's "text" column. Every id and reference is checked against the frozen list.
    python data/build/build_svq.py [--revision REV]"""
import argparse
import hashlib
import io
import os
import re
import sys

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import check_and_write, data_root  # noqa: E402

UNITS = [("bn_bd", c) for c in ("clean", "background_speech", "media_noise", "traffic_noise")] + [("bn_in", "clean")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--revision", default=None)
    a = ap.parse_args()
    out = data_root() / "svq"
    rows = []
    for loc, cond in UNITS:
        p = hf_hub_download("google/svq", f"2.0.0/utts_{loc}_{cond}.parquet", repo_type="dataset", revision=a.revision,
                            local_dir=str(out / "_raw"))
        pf = pq.ParquetFile(p)
        d = out / f"{loc}_{cond}"
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg, columns=["utt_id", "waveform", "text"]).to_pylist():
                x, sr = sf.read(io.BytesIO(r["waveform"]["bytes"]), dtype="float32", always_2d=False)
                if x.ndim > 1:
                    x = x.mean(axis=1)
                if sr != 16000:
                    x = soxr.resample(x, sr, 16000, quality="HQ").astype(np.float32)
                sid = re.sub(r"[^A-Za-z0-9._-]+", "_", r["utt_id"])
                h = hashlib.md5(sid.encode()).hexdigest()[:2]
                os.makedirs(d / "audio" / h, exist_ok=True)
                fp = str(d / "audio" / h / f"{sid}.flac")
                sf.write(fp, np.clip(x, -1, 1), 16000, format="FLAC", subtype="PCM_16")
                rows.append({"id": f"svq/{loc}_{cond}/{r['utt_id']}", "audio_filepath": fp, "duration": round(len(x) / 16000, 4),
                             "text": r.get("text"), "unit": f"svq_{loc}_{cond}"})
    # one frozen list for the 5 units: check globally, then split per unit (stratum = svq_<unit>)
    rc = check_and_write("svq", rows, out / "_all.jsonl")
    import json
    allr = [json.loads(l) for l in open(out / "_all.jsonl", encoding="utf-8")]
    for loc, cond in UNITS:
        u = f"svq_{loc}_{cond}"
        with open(out / f"{u}.jsonl", "w", encoding="utf-8") as f:
            for r in allr:
                if r["stratum"] == u:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.remove(out / "_all.jsonl")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
