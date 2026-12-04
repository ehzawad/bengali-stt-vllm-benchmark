"""Long-form test set: 4 Bengali audiobook recordings (3.87 h) -> $DATA_ROOT/longform/ (16 kHz PCM16 WAV + manifests).

  f_atithi, f_monihara  Wikimedia Commons readings of two Tagore stories (CC BY-SA 4.0)
  m_chander, m_pather   YouTube audiobook episodes (not redistributable; downloaded by you with yt-dlp)
Steps per recording: download the original (Commons Special:FilePath / yt-dlp bestaudio), decode with bench/audio_io.py
(soundfile or PyAV, harness downmix, soxr HQ to 16 kHz), write audio16k.wav (PCM16), keep the first
trim_keep_first_frames samples as audio16k_trim.wav (only m_pather loses its last 2.46 s of outro), and compare frame
counts and sha256 with data/longform/RECORDINGS.json. A YouTube re-encode can change the bytes; then the sha256 check
fails and the frozen VAD pieces (data/longform/pieces) may no longer line up: longform_run.py records whether the live
VAD pieces equal the frozen ones.
Writes manifest.jsonl (trimmed files: the long-form benchmark) and manifest_full.jsonl (untrimmed: no-speech subset).
Book-text references: see data/longform/README.md (fetch_ws.py / fetch_nltr.py), checked against their sha256.
    python data/build/build_longform.py [--ytdlp yt-dlp]"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, data_root  # noqa: E402
sys.path.insert(0, str(REPO / "bench"))
import audio_io  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ytdlp", default="yt-dlp")
    a = ap.parse_args()
    out = data_root() / "longform"
    recs = json.load(open(REPO / "data/longform/RECORDINGS.json", encoding="utf-8"))
    man, full, rc = [], [], 0
    for r in recs:
        d = out / r["tag"]; d.mkdir(parents=True, exist_ok=True)
        origs = [p for p in d.glob("orig.*") if not p.name.endswith((".json", ".part"))]
        if not origs:
            if "commons.wikimedia.org" in r["url"]:
                name = urllib.parse.unquote(r["url"].split("File:", 1)[1])
                u = "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(name)
                req = urllib.request.Request(u, headers={"User-Agent": "bengali-stt-benchmark-rebuild/1.0"})
                (d / "orig.ogg").write_bytes(urllib.request.urlopen(req, timeout=300).read())
            else:
                subprocess.run([a.ytdlp, "--no-playlist", "-f", "bestaudio/best", "-o", str(d / "orig.%(ext)s"), r["url"]],
                               check=True)
            origs = [p for p in d.glob("orig.*") if not p.name.endswith((".json", ".part"))]
        o = origs[0]
        so = sha(o)
        print(f"{r['tag']}: original sha256 {'matches' if so == r['orig_sha256_when_fetched'] else 'DIFFERS from'} the one we used")
        x, info = audio_io.load_audio(o)
        w, wt = d / "audio16k.wav", d / "audio16k_trim.wav"
        sf.write(str(w), x, 16000, subtype="PCM_16")
        sf.write(str(wt), x[:r["trim_keep_first_frames"]], 16000, subtype="PCM_16")
        ok = len(x) == r["audio16k_frames"] and sha(wt) == r["audio16k_trim_wav_sha256"]
        print(f"  16 kHz frames {len(x)} (expected {r['audio16k_frames']}), trimmed wav sha256 "
              f"{'OK' if sha(wt) == r['audio16k_trim_wav_sha256'] else 'DIFFERS'}")
        rc |= 0 if ok else 1
        man.append({"name": r["name"], "set": "real", "source": r["url"], "path": str(wt),
                    "seconds": round(r["trim_keep_first_frames"] / 16000, 2)})
        full.append({"name": "yt_" + r["tag"], "set": "youtube", "source": r["url"], "path": str(w), "seconds": round(len(x) / 16000, 3)})
    for fn, rows in (("manifest.jsonl", man), ("manifest_full.jsonl", full)):
        with open(out / fn, "w", encoding="utf-8") as f:
            for m in rows:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print("wrote", out / "manifest.jsonl", "| audio checks:", "all OK" if rc == 0 else "some differ (see above)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
