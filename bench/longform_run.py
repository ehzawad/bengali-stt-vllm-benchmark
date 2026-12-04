"""Long-form readings (4 audiobook recordings) for every model through longform_eval.py, imported unchanged, so
every model gets the same pipeline per recording: audio_io.load_audio -> segment.make_pieces (Silero VAD, <= 25 s, the
deploy chunker) -> pieces sent concurrently (--concurrency, default 64 as every earlier long-form run) -> per-piece
rumble_common.collapse_repeats -> segment.stitch; recordings run one after another, so a recording's wall_s is that one
file end to end (audio decode + VAD + ASR + stitch) for a single user.
Chunking: the VAD runs live for every arm (timed), and the frozen VAD pieces shipped in data/longform/pieces are the
pieces decoded, so every model decodes identical pieces (live == frozen is recorded in OUT.pieces.json).
Only the per-piece request is swapped (by patching rumble_common / transcribe before longform_eval.main runs):
  --kind rumble   the Rumble chat request (rumble_common.body_for), streamed
  --kind voxtral | whisper   the OpenAI transcription request (client.transcribe_body; cap 500 / 444), streamed
  --kind ct2      no server: faster-whisper / CTranslate2 fp16 in this process, the pieces decoded one after another
                  (decode_accuracy.py's CT2Whisper settings: language bn, temperature 0 only, no timestamps / VAD / previous-text
                  conditioning / no-speech gating, beam --beam, max_new_tokens 444). Its VAD runs on the CPU (CPU-only torch
                  in that env); segment_s is reported apart so the ASR time can be compared on its own.
    python longform_run.py --kind K [--model DIR (ct2)] [--beam 4] [--pieces-dir DIR] -- <longform_eval.py args>"""
import argparse, asyncio, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("BENCH_REPO", str(HERE))


def main():
    i = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["rumble", "voxtral", "whisper", "ct2"])
    ap.add_argument("--model", default="")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--pieces-dir", default=os.environ.get("LF_PIECES", str(HERE.parent / "data/longform/pieces")))
    a = ap.parse_args(sys.argv[1:i])
    rest = sys.argv[i + 1:]
    import rumble_common as RC
    import transcribe as TR
    import client as XC
    if a.kind == "rumble":
        orig_body = RC.body_for

        def body_for(b64, seconds, model="rumble", tpw=1.313, stream=False):
            return orig_body(b64, seconds, model=model, tpw=tpw, stream=True)

        async def post_piece(session, url, body, stream=False, timeout=900):
            import json
            r = await XC.post(session, url, "rumble", json.dumps(body).encode(), "application/json", stream=True,
                              timeout=timeout)
            return r
        RC.body_for, RC.post_piece = body_for, post_piece
    elif a.kind in ("voxtral", "whisper"):
        RC.b64 = lambda b: b                                     # raw WAV bytes go into the multipart body

        def body_for(wav, seconds, model="rumble", tpw=1.313, stream=False):
            return XC.transcribe_body(wav, XC.CAPS[a.kind], model=model, stream=True)

        async def post_piece(session, url, body, stream=False, timeout=900):
            return await XC.post(session, url, a.kind, body[0], body[1], stream=True, timeout=timeout)
        RC.body_for, RC.post_piece = body_for, post_piece
    else:
        from faster_whisper import WhisperModel
        fw = WhisperModel(a.model, device="cuda", compute_type="float16")
        mx = 444
        kw = dict(language="bn", task="transcribe", beam_size=a.beam, temperature=0.0, condition_on_previous_text=False,
                  without_timestamps=True, vad_filter=False, max_new_tokens=mx, no_speech_threshold=None,
                  log_prob_threshold=None, compression_ratio_threshold=None)

        async def run_pieces(x, pieces, server, model, tpw, conc, progress=True, label=""):
            out = []
            for pc in pieces:
                seg = x[int(pc.start * RC.SR):int(pc.end * RC.SR)]
                t0 = time.monotonic()
                ss = list(fw.transcribe(seg, **kw)[0])
                nt = sum(len(s.tokens) for s in ss)
                out.append({"ok": True, "text": " ".join(s.text.strip() for s in ss if s.text.strip()), "ntok": nt,
                            "finish": "length" if nt >= mx else "stop",      # ESTIMATE: token count >= the cap
                            "ttft_s": None, "lat_s": time.monotonic() - t0})
            return out
        TR.run_pieces = run_pieces
    # record every recording's audio hash and piece sample offsets (identity of the chunking across arms is checked at
    # scoring time against the other arms and the frozen pieces of the earlier long-form runs)
    # Same chunking for every arm and GPU: the VAD runs live (its time stays in segment_s / wall_s), then the frozen
    # vad pieces (data/longform/pieces) are decoded when the recording has them; whether the live pieces equal the frozen ones is recorded per recording.
    import hashlib, json
    import numpy as np
    import soundfile as sf
    import segment as SG
    FZ = Path(a.pieces_dir)
    man = rest[rest.index("--manifest") + 1]
    by_n = {}
    for l in open(man, encoding="utf-8"):
        if l.strip():
            mm = json.loads(l)
            f = FZ / f"pieces_{mm['name']}_vad.json"
            if f.exists():
                by_n[sf.info(mm["path"]).frames] = (mm["name"], json.loads(f.read_text()))
    seen, orig_make = [], SG.make_pieces

    def make_pieces(x, chunker="vad", max_s=None, **kw):
        pieces, segi = orig_make(x, chunker, max_s=max_s, **kw)
        if len(x) <= 16000 * 60:                                   # the 3-s warm-up call
            return pieces, segi
        live = [[int(round(p.start * RC.SR)), int(round(p.end * RC.SR))] for p in pieces]
        name, fz = by_n.get(len(x), (None, None))
        used = "live"
        if chunker == "vad" and fz is not None:
            fp = []
            for q in fz["pieces"]:
                pc = SG.Piece(q["start"], q["end"]); pc.overlap_prev, pc.forced = q["overlap_prev"], q["forced"]
                fp.append(pc)
            frozen = [[int(round(p.start * RC.SR)), int(round(p.end * RC.SR))] for p in fp]
            seg2 = dict(segi); seg2.update({k: v for k, v in fz["segi"].items() if k in ("forced_cuts", "speech_s")})
            pieces, segi, used = fp, seg2, "frozen"
        seen.append({"name": name, "n_samples": int(len(x)),
                     "audio_sha256": hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(), "chunker": chunker,
                     "decoded": used, "live_equals_frozen": (live == frozen) if used == "frozen" else None,
                     "pieces": [[int(round(p.start * RC.SR)), int(round(p.end * RC.SR)), bool(p.forced), bool(p.overlap_prev)]
                                for p in pieces]})
        return pieces, segi
    SG.make_pieces = make_pieces
    TR.SG.make_pieces = make_pieces
    import longform_eval as EL
    sys.argv = ["longform_eval.py"] + rest
    out = rest[rest.index("--out") + 1]
    try:
        EL.main()
    finally:
        Path(out + ".pieces.json").write_text(json.dumps({"kind": a.kind, "recordings": seen}))


if __name__ == "__main__":
    main()
