"""No-speech set, rebuildable part: the 299 non-speech stretches (1-10 s) cut from the 4 untrimmed long-form recordings
(start times and lengths frozen in data/manifests/nospeech.jsonl) -> $DATA_ROOT/nospeech/ (FLAC + manifest.jsonl).
Each stretch is x[start:start+frames] of audio16k.wav, peak-limited to -1 dBFS and rounded to int16 exactly as built
(round(y * 32767)); the int16 sha256 of every clip is checked against the frozen value.
The other 800 clips (450 MUSAN noise mixes, 350 synthetic room-tone / near-silence clips) are not
rebuilt here: their ids, kinds, durations and MUSAN source files are listed in the manifest, and the published
hypotheses for all 1,099 clips are in results/per_utterance/nospeech/.
    python data/build/build_nospeech_subset.py        (needs data/build/build_longform.py first)"""
import hashlib
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, data_root  # noqa: E402


def main():
    root = data_root()
    full = {m["name"]: m for m in map(json.loads, open(root / "longform/manifest_full.jsonl", encoding="utf-8"))}
    out = root / "nospeech"; (out / "audio").mkdir(parents=True, exist_ok=True)
    rows, ok, n = [], 0, 0
    cache = {}
    for r in map(json.loads, open(REPO / "data/manifests/nospeech.jsonl", encoding="utf-8")):
        if r["kind"] != "longform_nonspeech":
            continue
        if r["recording"] not in cache:
            cache = {r["recording"]: sf.read(full[r["recording"]]["path"], dtype="float32")[0]}
        x = cache[r["recording"]]
        j = int(round(r["start_s"] / 0.032))
        y = x[j * 512:j * 512 + r["frames"]].astype(np.float64)
        pk = np.max(np.abs(y)); lim = 10 ** (-1.0 / 20)
        y = y * (lim / pk) if pk > lim else y
        q = np.round(y * 32767).astype(np.int16)
        n += 1; ok += hashlib.sha256(q.tobytes()).hexdigest() == r["pcm_int16_sha256"]
        p = out / "audio" / (r["id"].split("/", 1)[1] + ".flac")
        sf.write(str(p), q, 16000, subtype="PCM_16", format="FLAC")
        rows.append({"id": r["id"], "audio_filepath": str(p), "duration": len(q) / 16000, "text": "", "kind": r["kind"]})
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"no-speech subset: {n} clips, {ok} identical to the published audio (int16 sha256)")
    return 0 if ok == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
