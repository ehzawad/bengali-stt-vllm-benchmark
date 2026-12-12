"""Long-form evaluation against a running server: chunker x recording -> WER/CER vs the joined reference, RTF.

    python eval_longform.py --manifest concat_set/manifest.jsonl --server URL --out OUT.json
                            [--chunkers vad,energy,fixed,oracle] [--sets 3min,long] [--parallel 32] [--tpw 1.313]

Chunkers: vad (Silero, <= 25 s, cuts in pauses, overlap only at forced cuts), energy (the benchmark harness's 25 s
pause search), fixed (hard 30 s cuts), oracle (the original utterance boundaries: per-utterance decoding, the
reference point that isolates the cost of segmentation; only for the concatenated set).
Recordings run one after another, so each wall time is that recording alone with --parallel pieces at once.
Scoring: the benchmark scorer's normalisation (bench_score.norm) on the whole recording; pooled WER/CER = summed edits
over summed reference words/chars. Paired bootstrap over recordings for each chunker vs vad."""
import argparse
import asyncio
import json
import os
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import audio_io  # noqa: E402
import rumble_common as RC  # noqa: E402
import segment as SG  # noqa: E402
import transcribe as TR  # noqa: E402

sys.path.insert(0, os.environ.get("BENCH_REPO") or str(HERE))
from bench_score import norm  # noqa: E402
import jiwer  # noqa: E402


def edits(ref, hyp):
    r, h = norm(ref), norm(hyp)
    w = jiwer.process_words([r], [h if h else "*"])
    c = jiwer.process_characters([r], [h if h else "*"])
    return {"we": w.substitutions + w.deletions + w.insertions, "wn": len(r.split()),
            "wsub": w.substitutions, "wdel": w.deletions, "wins": w.insertions,
            "ce": c.substitutions + c.deletions + c.insertions, "cn": len(r)}


def boot(a_e, b_e, n, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    a_e, b_e, n = map(np.asarray, (a_e, b_e, n))
    idx = rng.integers(0, len(n), (B, len(n)))
    d = (a_e[idx].sum(1) - b_e[idx].sum(1)) / n[idx].sum(1) * 100
    return [round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunkers", default="vad,energy,fixed,oracle")
    ap.add_argument("--sets", default="3min,long")
    ap.add_argument("--parallel", type=int, default=32, help="pieces of one recording sent at once")
    ap.add_argument("--tpw", type=float, default=1.313)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    M = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    M = [m for m in M if m.get("set", "x") in a.sets.split(",") or "set" not in m]
    if a.limit:
        M = M[:a.limit]
    chunkers = a.chunkers.split(",")
    prev = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {"rows": []}
    done = {(r["name"], r["chunker"]) for r in prev["rows"]}
    rows = prev["rows"]
    # warm the server (and the VAD model)
    TR.transcribe_array(np.zeros(16000 * 3, np.float32) + 1e-4, a.server, "fixed", conc=2, tpw=a.tpw, progress=False)
    SG.speech_probs(np.zeros(16000, np.float32))
    for m in M:
        x = None
        for ch in chunkers:
            if (m["name"], ch) in done or (ch == "oracle" and "clips" not in m):
                continue
            if x is None:
                t0 = time.perf_counter(); x, ainfo = audio_io.load_audio(m["path"]); t_dec = time.perf_counter() - t0
            t0 = time.perf_counter()
            if ch == "oracle":
                pcs = [SG.Piece(c["start"], c["end"]) for c in m["clips"]]
                res = asyncio.run(TR.run_pieces(x, pcs, a.server, "rumble", a.tpw, a.parallel, False))
                texts = [RC.collapse_repeats(r["text"]) for r in res]
                hyp = " ".join(t for t in texts if t)
                info = {"n_pieces": len(pcs), "forced_cuts": 0, "cap_hits": sum(r["finish"] == "length" for r in res),
                        "timing": {}}
            else:
                hyp, info = TR.transcribe_array(x, a.server, ch, None, a.parallel, "rumble", a.tpw,
                                                label=f"{m['name']}|{ch}", progress=False)
            wall = time.perf_counter() - t0 + t_dec
            row = {"name": m["name"], "set": m.get("set"), "source": m.get("source"), "chunker": ch,
                   "seconds": ainfo["seconds"], "wall_s": round(wall, 3), "rtf": round(wall / ainfo["seconds"], 5),
                   "decode_s": round(t_dec, 3), **{k: info.get(k) for k in ("n_pieces", "forced_cuts", "cap_hits",
                                                                            "speech_s", "overlap_words_dropped")},
                   "segment_s": info["timing"].get("segment_s"), "asr_s": info["timing"].get("asr_s"),
                   "client_maxrss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1), "hyp": hyp}
            if m.get("ref"):
                row.update(edits(m["ref"], hyp))
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("name", "chunker", "seconds", "wall_s", "n_pieces", "forced_cuts",
                                                      "we", "wn")}), flush=True)
            Path(a.out).write_text(json.dumps({"rows": rows}, ensure_ascii=False))
    # summary
    summ = {}
    for s in sorted({r["set"] for r in rows}):
        summ[s] = {}
        for ch in chunkers:
            R = sorted((r for r in rows if r["set"] == s and r["chunker"] == ch), key=lambda r: r["name"])
            if not R:
                continue
            e = {"n": len(R), "hours": round(sum(r["seconds"] for r in R) / 3600, 2),
                 "rtf_mean": round(float(np.mean([r["rtf"] for r in R])), 5),
                 "wall_s_per_audio_hour": round(sum(r["wall_s"] for r in R) / (sum(r["seconds"] for r in R) / 3600), 1),
                 "pieces": sum(r["n_pieces"] for r in R), "forced_cuts": sum(r["forced_cuts"] or 0 for r in R),
                 "cap_hits": sum(r["cap_hits"] or 0 for r in R)}
            if "we" in R[0]:
                e.update(wer=round(100 * sum(r["we"] for r in R) / sum(r["wn"] for r in R), 2),
                         cer=round(100 * sum(r["ce"] for r in R) / sum(r["cn"] for r in R), 2),
                         ins=sum(r["wins"] for r in R), dels=sum(r["wdel"] for r in R), subs=sum(r["wsub"] for r in R))
                V = {r["name"]: r for r in rows if r["set"] == s and r["chunker"] == "vad"}
                if ch != "vad" and V and all(r["name"] in V for r in R):
                    e["minus_vad_wer_ci95"] = boot([r["we"] for r in R], [V[r["name"]]["we"] for r in R],
                                                   [r["wn"] for r in R])
            summ[s][ch] = e
    Path(a.out).write_text(json.dumps({"label": a.label, "summary": summ, "rows": rows}, ensure_ascii=False, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
