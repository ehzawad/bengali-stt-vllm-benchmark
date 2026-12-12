"""Speed workloads -> $DATA_ROOT/workloads/{latency600,users_at_once,mix200}/ (manifest.json + wav/ 16 kHz PCM16).

The published workloads (data/workloads/*.json: ids, buckets, durations, sha256 of every WAV) mix clips of public test
sets (FLEURS, BanSpeech, SUBAK.KO, Ben-10, Kathbath, IndicVoices, SPRING-INX, Vaani, Common Voice) with clips of
the non-public mixed panel, so they cannot be rebuilt exactly from public data. This script builds DURATION-MATCHED
SUBSTITUTES from the public sets you have already built: one clip per published clip, cut to exactly its duration
(clips <= 6.5 s from Google SVQ, longer ones from the frozen VAD pieces of the long-form audiobooks; a clip longer than
every piece is cut from the recording starting at a piece, src "<piece>+"), numpy default_rng(0). Speed depends on
clip duration and output length, not on the speaker; but the substitute clips do not keep every model's output length
(on a re-run on the same GPU type Rumble / Slim Voxtral wrote ~15 % fewer tokens than on the original clips, Whisper ~5 % fewer),
so ratios to Rumble move: Slim Voxtral 2.23x vs 2.25x published, Whisper vLLM 3.74x vs 3.50x, CT2 beam 4 8.70x vs 7.90x.
    python data/build/build_workloads.py [--which latency600,users_at_once,mix200]"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, data_root  # noqa: E402
SPEC = {"latency600": "latency600.json", "users_at_once": "users_at_once1200.json", "mix200": "mix200.json"}


def pools(root):
    svq = []
    for f in sorted(glob.glob(str(root / "svq/svq_*.jsonl"))):
        svq += [json.loads(l) for l in open(f, encoding="utf-8")]
    pieces = []
    lf = {m["name"]: m for m in map(json.loads, open(root / "longform/manifest.jsonl", encoding="utf-8"))}
    for f in sorted(glob.glob(str(REPO / "data/longform/pieces/pieces_*_vad.json"))):
        name = os.path.basename(f)[len("pieces_"):-len("_vad.json")]
        for i, p in enumerate(json.load(open(f))["pieces"]):
            pieces.append({"rec": lf[name]["path"], "start": p["start"], "end": p["end"], "id": f"{name}_{i:04d}",
                           "seconds": round(p["end"] - p["start"], 3), "rec_s": lf[name]["seconds"]})
    return svq, pieces


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--which", default="latency600,users_at_once,mix200")
    a = ap.parse_args()
    root = data_root()
    svq, pieces = pools(root)
    cache = {}
    for w in a.which.split(","):
        ref = json.load(open(REPO / "data/workloads" / SPEC[w], encoding="utf-8"))
        rng = np.random.default_rng(0)
        out = root / "workloads" / w; (out / "wav").mkdir(parents=True, exist_ok=True)
        used = set()

        def pick(sec):
            pool = svq if sec <= 6.5 else pieces
            dur = lambda c: c.get("duration") or c.get("seconds")  # noqa: E731
            cand = [c for c in pool if dur(c) >= sec and c["id"] not in used]
            if not cand:      # pool exhausted: allow repeats (recorded in "src")
                cand = [c for c in pool if dur(c) >= sec]
            if not cand:      # longer than every VAD piece (3 mix200 clips are 25-29 s): the recording from a piece's start
                cand = [dict(c, end=c["start"] + sec, id=c["id"] + "+") for c in pieces if c["start"] + sec <= c["rec_s"]]
            c = cand[int(rng.integers(len(cand)))]
            used.add(c["id"])
            return c

        man = {"substitute_for": SPEC[w], "note": "duration-matched public substitute (data/build/build_workloads.py)",
               "clips": [], "warmup": []}
        for part in ("clips", "warmup"):
            for k, r in enumerate(ref[part]):
                c = pick(r["seconds"])
                if "audio_filepath" in c:
                    x, sr = sf.read(c["audio_filepath"], dtype="float32")
                else:
                    if c["rec"] not in cache:
                        cache = {c["rec"]: sf.read(c["rec"], dtype="float32")[0]}
                    x = cache[c["rec"]][int(round(c["start"] * 16000)):int(round(c["end"] * 16000))]
                x = x[:int(round(r["seconds"] * 16000))]          # cut to the published clip's duration
                fn = f"{part}_{k:04d}.wav"
                sf.write(str(out / "wav" / fn), x, 16000, subtype="PCM_16")
                man[part].append({"id": f"{w}_{part}_{k:04d}", "src": c["id"], "bucket": r.get("bucket", "mix"),
                                  "seconds": round(len(x) / 16000, 3), "path": fn})
        json.dump(man, open(out / "manifest.json", "w"), ensure_ascii=False, indent=1)
        print(w, len(man["clips"]), "clips +", len(man["warmup"]), "warm-up ->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
