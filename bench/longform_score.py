"""Long-form (audiobook) scoring on CPU: book-text reference, one frozen reference span per recording, pooled WER/CER.

    python longform_score.py --refs-dir REFS --spans ../data/longform/SPANS.json --rows LABEL=rows.json [LABEL=rows.json ...]
                             --out longform_scores.json [--check ../results/xarch/XAB_SCORES.json --check-key RTX_A6000]

rows.json = {"rows": [...]} in longform_eval.py's row layout (name real_<tag>, chunker, seconds, wall_s, n_pieces,
cap_hits, segment_s, asr_s, hyp). Only the "vad" rows of the 4 recordings are used.
Reference: the book text of each recording (fetched with data/longform/fetch_ws.py / fetch_nltr.py, see
data/longform/README.md), '### page' lines dropped, normalised with the harness scorer bench_score.norm. The span
(first .. last book word) of every recording was fixed once and is shipped in data/longform/SPANS.json; every model
is scored on exactly that span. A hypothesis is trimmed to its own first .. last
4-gram anchor on the span (widened by span words its anchors leave uncovered), so channel intros / outros outside the
book text are not counted; the untrimmed score is reported as wer_whole_hyp.
Caveat: the reference is the printed book, not a verbatim transcript (older spellings, words the reader skips or adds
count as errors for every model). Use these numbers to compare models on the same audio, not as absolute accuracy.
Pooling: WER = summed edits / summed span words over the 4 recordings; CER = sum(per-recording CER x span characters)
/ summed span characters (per-recording CER rounded to 2 decimals first, as in the published tables).
"""
import argparse
import bisect
import json
import sys
from collections import defaultdict
from pathlib import Path

import jiwer

import views
from bench_score import norm

REFS = {"f_monihara": "monihara", "f_atithi": "atithi", "m_pather": "pather", "m_chander": "chander"}


def book_words(p):
    lines = [l for l in Path(p).read_text(encoding="utf-8").splitlines() if not l.startswith("### ")]
    return norm(" ".join(lines)).split()


def lis_chain(pairs):
    tails, tails_idx, prev = [], [], [None] * len(pairs)
    for k, (i, j) in enumerate(pairs):
        pos = bisect.bisect_left(tails, j)
        if pos == len(tails):
            tails.append(j); tails_idx.append(k)
        else:
            tails[pos] = j; tails_idx[pos] = k
        prev[k] = tails_idx[pos - 1] if pos else None
    out, k = [], tails_idx[-1] if tails_idx else None
    while k is not None:
        out.append(pairs[k]); k = prev[k]
    return out[::-1]


def chain(H, R, n=4):
    idx = defaultdict(list)
    for j in range(len(R) - n + 1):
        idx[tuple(R[j:j + n])].append(j)
    pairs = [(i, idx[tuple(H[i:i + n])][0]) for i in range(len(H) - n + 1) if len(idx.get(tuple(H[i:i + n]), [])) == 1]
    return lis_chain(pairs)


def trim_hyp(H, Rs, n=4):
    ch = chain(H, Rs, n)
    if not ch:
        return H, 0, 0
    (i0, j0), (i1, j1) = ch[0], ch[-1]
    a = max(0, i0 - j0)
    b = min(len(H), i1 + n + (len(Rs) - (j1 + n)))
    return H[a:b], a, len(H) - b


def score(ref, hyp):
    w = jiwer.process_words([ref], [hyp if hyp else "*"])
    c = jiwer.process_characters([ref], [hyp if hyp else "*"])
    nw = len(ref.split())
    return {"wer": round(100 * (w.substitutions + w.deletions + w.insertions) / nw, 2),
            "cer": round(100 * (c.substitutions + c.deletions + c.insertions) / len(ref), 2),
            "sub": w.substitutions, "del": w.deletions, "ins": w.insertions, "ref_words": nw, "hyp_words": len(hyp.split())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs-dir", required=True); ap.add_argument("--spans", required=True)
    ap.add_argument("--rows", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--check", default=""); ap.add_argument("--check-key", default="")
    ap.add_argument("--tol", type=float, default=0.0)
    a = ap.parse_args()
    spans = json.load(open(a.spans, encoding="utf-8"))
    refw = {t: book_words(Path(a.refs_dir) / f"{f}.txt") for t, f in REFS.items()}
    for t, s in spans.items():
        assert s["book_words"] == len(refw[t]), f"{t}: book text has {len(refw[t])} words, the frozen span expects " \
                                                f"{s['book_words']} (re-fetch the reference, see data/longform/README.md)"
    span_w = {t: refw[t][spans[t]["start_word"]:spans[t]["end_word"]] for t in REFS}
    span_txt = {t: " ".join(w) for t, w in span_w.items()}
    res = {}
    for spec in a.rows:
        lab, p = spec.split("=", 1)
        rows = [r for r in json.load(open(p, encoding="utf-8"))["rows"] if r["chunker"] == "vad" and r["name"].startswith("real_")]
        assert len(rows) == 4, f"{p}: {len(rows)} vad recordings, expected 4"
        per = {}
        for r in rows:
            t = r["name"].replace("real_", "", 1)
            H = norm(r["hyp"]).split()
            Ht, ch_, ct_ = trim_hyp(H, span_w[t])
            per[t] = dict(score(span_txt[t], " ".join(Ht)), wer_whole_hyp=score(span_txt[t], " ".join(H))["wer"],
                          hyp_cut_head=ch_, hyp_cut_tail=ct_)
        we = sum(e["sub"] + e["del"] + e["ins"] for e in per.values()); wn = sum(e["ref_words"] for e in per.values())
        ce = sum(e["cer"] * len(span_txt[t]) / 100 for t, e in per.items()); cn = sum(len(span_txt[t]) for t in per)
        rw = {r["name"].replace("real_", "", 1): r for r in rows}
        secs = sum(r["seconds"] for r in rows); walls = [r.get("wall_s") or 0 for r in rows]
        e = {"wer": round(100 * we / wn, 2), "cer": round(100 * ce / cn, 2), "ref_words": wn,
             "per_recording_wer": {t: x["wer"] for t, x in sorted(per.items())},
             "cap_hits": sum(r.get("cap_hits") or 0 for r in rows),
             "loop_runs_ge4": sum(views.loop_runs(norm(r["hyp"]).split(), 4)[0] for r in rows),
             "n_pieces": sum(r["n_pieces"] for r in rows), "audio_s": round(secs, 1)}
        if all(w > 0 for w in walls):
            lg = max(rw, key=lambda t: rw[t]["seconds"])
            e.update(wall_s=round(sum(walls), 1), rtf=round(sum(walls) / secs, 5),
                     longest={"recording": lg, "audio_s": rw[lg]["seconds"], "wall_s": rw[lg]["wall_s"],
                              "rtf": round(rw[lg]["wall_s"] / rw[lg]["seconds"], 5), "wer": per[lg]["wer"]})
        res[lab] = e
        print(f"{lab:28s} WER {e['wer']:6.2f}  CER {e['cer']:5.2f}  wall {e.get('wall_s', '-')} s  pieces {e['n_pieces']}")
    Path(a.out).write_text(json.dumps({"rows": res}, ensure_ascii=False, indent=1))
    if a.check:
        pub = json.load(open(a.check, encoding="utf-8"))["longform"]
        bad = []
        for lab, e in res.items():
            key = f"{a.check_key}|{lab}" if a.check_key else lab
            if key not in pub:
                continue
            for k in ("wer", "cer", "wall_s", "n_pieces", "cap_hits", "loop_runs_ge4"):
                if k in e and k in pub[key] and abs(e[k] - pub[key][k]) > a.tol:
                    bad.append(f"{key} {k}: {e[k]} vs published {pub[key][k]}")
        print("CHECK:", "OK" if not bad else f"{len(bad)} differences"); [print("  ", b) for b in bad]
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
