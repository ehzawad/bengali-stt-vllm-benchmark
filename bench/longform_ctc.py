"""Audiobook (long-form) decode for the CTC models of decode_ctc.py, on the frozen VAD pieces, in longform_eval.py's row
layout, so longform_score.py scores it unchanged next to the published rows.

    python longform_ctc.py --kind nemo_ctc|wav2vec2_ctc --model DIR_FILE_OR_ID --label L --out rows_L.json
                           [--manifest $DATA_ROOT/longform/manifest.jsonl] [--pieces-dir ../data/longform/pieces]
                           [--device cpu|cuda] [--threads N] [--keep-special]

Per recording: audio_io.load_audio -> the frozen pieces of data/longform/pieces/pieces_<name>_vad.json (the pieces
every published model decoded) -> per piece PCM16 WAV staging -> decode_ctc.py backend, batch 1 -> per-piece
rumble_common.collapse_repeats -> segment.stitch. No server and no timing: wall_s stays empty.
Score: python longform_score.py --refs-dir $DATA_ROOT/longform/refs --spans ../data/longform/SPANS.json \\
           --rows L=rows_L.json --out lf_L.json
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode_ctc as DC  # noqa: E402
import torch  # noqa: E402
import audio_io  # noqa: E402
import rumble_common as RC  # noqa: E402
import segment as SG  # noqa: E402

HERE = Path(__file__).resolve().parent
NAMES = ["real_f_atithi", "real_f_monihara", "real_m_chander", "real_m_pather"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["nemo_ctc", "wav2vec2_ctc"])
    ap.add_argument("--model", required=True); ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=os.path.join(os.environ.get("DATA_ROOT", "."), "longform", "manifest.jsonl"))
    ap.add_argument("--pieces-dir", default=str(HERE.parent / "data" / "longform" / "pieces"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--keep-special", action="store_true")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    M = [json.loads(l) for l in open(a.manifest, encoding="utf-8") if l.strip()]
    M = [m for m in M if m["name"] in NAMES]
    assert [m["name"] for m in M] == NAMES, [m["name"] for m in M]
    be = (DC.NemoCTC if a.kind == "nemo_ctc" else DC.Wav2Vec2CTC)(a.model, a.device)
    be.keep_special = a.keep_special
    rows, side, t0 = [], [], time.time()
    for m in M:
        x, ainfo = audio_io.load_audio(m["path"])
        fz = json.load(open(os.path.join(a.pieces_dir, f"pieces_{m['name']}_vad.json"), encoding="utf-8"))
        pieces = []
        for q in fz["pieces"]:
            pc = SG.Piece(q["start"], q["end"]); pc.overlap_prev, pc.forced = q["overlap_prev"], q["forced"]
            pieces.append(pc)
        with tempfile.TemporaryDirectory(prefix="lf_ctc_") as td:
            paths = []
            for i, pc in enumerate(pieces):        # the staging of asr_core.decode: clip, PCM16 WAV
                p = os.path.join(td, f"piece_{i:04d}.wav")
                sf.write(p, np.clip(x[int(pc.start * RC.SR):int(pc.end * RC.SR)], -1.0, 1.0), 16000, subtype="PCM_16")
                paths.append(p)
            texts = [r.text for r in be.transcribe(paths)]
            raws = [p["raw"] for p in be.pieces]
        col = [RC.collapse_repeats(t) for t in texts]
        hyp, dropped = SG.stitch(col, pieces)
        rows.append({"name": m["name"], "set": m.get("set"), "source": m.get("source"), "chunker": "vad",
                     "seconds": ainfo["seconds"], "wall_s": None, "rtf": None, "n_pieces": len(pieces),
                     "forced_cuts": fz["segi"].get("forced_cuts"), "cap_hits": 0, "speech_s": fz["segi"].get("speech_s"),
                     "overlap_words_dropped": dropped, "segment_s": None, "asr_s": None, "hyp": hyp})
        side.append({"name": m["name"], "n_samples": int(len(x)), "audio_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
                     "pieces": [{"start": p.start, "end": p.end, "text": t, "raw": r} for p, t, r in zip(pieces, texts, raws)]})
        print(m["name"], len(pieces), "pieces", flush=True)
    meta = {"label": a.label, "kind": a.kind, "model": a.model, "backend": be.desc, "device": a.device,
            "special_markers": "kept" if a.keep_special else "word boundary", "seconds": round(time.time() - t0, 1),
            **DC.versions()}
    Path(a.out).write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False))
    Path(a.out + ".pieces.json").write_text(json.dumps({"meta": meta, "recordings": side}, ensure_ascii=False))
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
