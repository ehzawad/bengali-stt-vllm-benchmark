#!/usr/bin/env python
"""Long-form transcription through a running vLLM server (launch_server.sh): any audio/video file -> Bengali text.

    python transcribe.py INPUT [INPUT ...] --server http://127.0.0.1:8000 [--chunker vad|energy|fixed]
                         [--max-chunk 25] [--concurrency 32] [--out-dir DIR] [--tpw 1.313] [--model rumble]

Pipeline per file: decode + downmix + resample once (audio_io) -> segment (segment.py; Silero VAD by default) ->
pieces sent CONCURRENTLY (bounded by --concurrency; each piece's WAV payload is built only when its request starts,
so memory stays at the decoded audio plus `concurrency` payloads) -> per-piece repeat collapse -> stitch (overlap
dedup at forced cuts). Progress goes to stderr. Writes <name>.txt and <name>.json (pieces, timings) to --out-dir;
prints the text when no --out-dir is given."""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import audio_io  # noqa: E402
import rumble_common as RC  # noqa: E402
import segment as SG  # noqa: E402


async def run_pieces(x, pieces, server, model, tpw, conc, progress=True, label=""):
    import aiohttp
    sem = asyncio.Semaphore(conc)
    res = [None] * len(pieces)
    done = [0]
    t0 = time.monotonic()
    tot = sum(p.end - p.start for p in pieces)

    async def one(i, pc, sess):
        async with sem:
            seg = x[int(pc.start * RC.SR):int(pc.end * RC.SR)]
            body = RC.body_for(RC.b64(RC.wav16_bytes(seg)), len(seg) / RC.SR, model=model, tpw=tpw)
            for attempt in range(3):
                r = await RC.post_piece(sess, server, body)
                if r["ok"]:
                    break
                await asyncio.sleep(1 + attempt)
            res[i] = r
            done[0] += 1
            if progress and (done[0] % max(1, len(pieces) // 20) == 0 or done[0] == len(pieces)):
                el = time.monotonic() - t0
                print(f"[{label}] {done[0]}/{len(pieces)} pieces, {el:.1f} s, ~{tot * done[0] / len(pieces) / max(el, 1e-6):.0f}x"
                      " real time", file=sys.stderr, flush=True)

    conn = aiohttp.TCPConnector(limit=conc + 4)
    async with aiohttp.ClientSession(connector=conn) as sess:
        await asyncio.gather(*(one(i, p, sess) for i, p in enumerate(pieces)))
    return res


def transcribe_array(x, server, chunker="vad", max_s=None, conc=32, model="rumble", tpw=1.313, label="", progress=True,
                     probs=None):
    t = {}
    t0 = time.perf_counter()
    pieces, segi = SG.make_pieces(x, chunker, max_s=max_s, **({"probs": probs} if probs is not None and chunker.startswith("vad") else {}))
    t["segment_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    res = asyncio.run(run_pieces(x, pieces, server, model, tpw, conc, progress, label))
    t["asr_s"] = time.perf_counter() - t1
    bad = [i for i, r in enumerate(res) if not r["ok"]]
    if bad:
        raise RuntimeError(f"{len(bad)} pieces failed, first: {res[bad[0]].get('err')}")
    texts = [RC.collapse_repeats(r["text"]) for r in res]
    text, dropped = SG.stitch(texts, pieces)
    info = {"chunker": chunker, "max_s": max_s, "n_pieces": len(pieces), **segi, "overlap_words_dropped": dropped,
            "cap_hits": sum(r["finish"] == "length" for r in res), "timing": {k: round(v, 3) for k, v in t.items()},
            "pieces": [{"start": round(p.start, 3), "end": round(p.end, 3), "overlap_prev": p.overlap_prev,
                        "forced": p.forced, "ntok": r["ntok"], "finish": r["finish"], "text": tx}
                       for p, r, tx in zip(pieces, res, texts)]}
    return text, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--server", default=os.environ.get("RUMBLE_SERVER", "http://127.0.0.1:8000"))
    ap.add_argument("--model", default="rumble", help="served model name")
    ap.add_argument("--chunker", default="vad", choices=["vad", "vad_v1", "energy", "fixed"])
    ap.add_argument("--max-chunk", type=float, default=None, help="seconds (vad default 25, fixed default 30)")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--tpw", type=float, default=1.313, help="decoding-guard tokens per word (R release: 1.3775)")
    ap.add_argument("--out-dir", default="")
    a = ap.parse_args()
    for inp in a.inputs:
        t0 = time.perf_counter()
        x, ainfo = audio_io.load_audio(inp)
        t_load = time.perf_counter() - t0
        print(f"[{Path(inp).name}] {ainfo['seconds'] / 60:.1f} min decoded in {t_load:.1f} s ({ainfo['reader']}, "
              f"{ainfo['orig_sr']} Hz x {ainfo['channels']})", file=sys.stderr, flush=True)
        text, info = transcribe_array(x, a.server, a.chunker, a.max_chunk, a.concurrency, a.model, a.tpw,
                                      label=Path(inp).name)
        wall = time.perf_counter() - t0
        info.update(audio=ainfo, decode_s=round(t_load, 3), wall_s=round(wall, 3),
                    rtf=round(wall / max(ainfo["seconds"], 1e-9), 5), rtfx=round(ainfo["seconds"] / wall, 1))
        print(f"[{Path(inp).name}] {info['n_pieces']} pieces, wall {wall:.1f} s, RTFx {info['rtfx']}", file=sys.stderr)
        if a.out_dir:
            od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
            (od / (Path(inp).stem + ".txt")).write_text(text + "\n", encoding="utf-8")
            (od / (Path(inp).stem + ".json")).write_text(json.dumps({"text": text, **info}, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
        else:
            print(text)


if __name__ == "__main__":
    main()
