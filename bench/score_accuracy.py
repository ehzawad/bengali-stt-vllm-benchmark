"""Accuracy scoring on CPU from per-utterance files (results/per_utterance/ or your own export_predictions.py output).

    python score_accuracy.py --dir ../results/per_utterance --out acc_scores.json [--check ../results/xarch/XAB_SCORES.json]
                             [--check-tug ../results/rumble_vs_whisper/TUG_SCORES.json] [--tol 0]

Scorer (the one behind every published accuracy number):
  - normaliser bnnorm.normalize on reference and hypothesis (punctuation to spaces, whitespace collapse, NFC);
  - view D hypothesis: each 25-s piece's text through views.collapse (>= 4 copies of a 1-4 word n-gram -> one copy),
    pieces joined; identical for every model;
  - jiwer word / character edit counts per utterance; utterances with an empty normalised reference are skipped;
    pooled WER = summed word edits / summed reference words (CER likewise);
  - 95 % intervals: stratified cluster bootstrap, 10,000 draws, numpy default_rng(SEED); within each stratum (sorted)
    clusters are speakers when every row of the stratum has a speaker id, else normalised reference sentences; the
    same resampled clusters are used for every model, so differences between models are paired.
Groups: SVQ pooled (5 units), code-mixed SPRING-INX, code-mixed lectures (MUCS 2021 blind),
mixed panel, the Kaggle validation subset, and the SPRING code-mixed test rows; no-speech = share of
non-empty hypotheses. Model order and the reference model (R16 = Rumble-2-Flash-bn bf16) follow ORDER below.
--check compares the recomputed numbers with a published results file and exits 1 on any difference > --tol.
Removed rows: a set folder may hold removed_<name>.json (ids + per-model summed counts of clips taken out of the
shipped files, e.g. the 148 Karya clips of mixed_panel, for licence reasons). Then the group also gets 'full_set' point
WER / CER = shipped counts + removed totals, and --check compares those with the published numbers (the published
intervals need per-clip counts and are not compared for such a group).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import views
from bench_score import norm as bench_norm

SEED, DRAWS = 2026_0903, 10000          # the seed of every published interval (digit separator only)
ORDER = ["R16", "R8", "VS16", "VS4", "TW", "TC4", "TCG", "THF", "TRW"]
LABELS = {"R16": "Rumble-2-Flash-bn (bf16)", "R8": "Rumble-2-Flash-bn-FP8", "VS16": "Voxtral-Mini-Slim-bn (bf16)",
          "VS4": "Voxtral-Mini-Slim-bn-NVFP4", "TW": "Tugstugi Whisper-medium, vLLM greedy",
          "TC4": "Tugstugi Whisper-medium, faster-whisper beam 4", "TCG": "Tugstugi Whisper-medium, faster-whisper greedy",
          "THF": "Tugstugi Whisper-medium, HF transformers Kaggle-notebook recipe (fp32 beam 4)",
          "TRW": "Tugstugi regional Whisper-medium, vLLM greedy"}
GROUPS = {  # group -> (set folder, stratum filter or None)
    "SVQ pooled": ("svq", None),
    "code-mixed SPRING-INX": ("cm_spring", None),
    "code-mixed lectures": ("cm_mucs_blind", None),
    "mixed panel": ("mixed_panel", None),
    "SPRING code-mixed test rows": ("cm_spring_cm", None),
    "kaggle_valid_tugsmall": ("kaggle_valid", "kaggle_valid_tugsmall"),
}
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]  # noqa: E731


def load_set(d, setname, stratum):
    sd = Path(d) / setname
    if not (sd / "refs.jsonl").exists():
        return None, {}
    refs = {r["id"]: r for r in jl(sd / "refs.jsonl") if stratum is None or r["stratum"] == stratum}
    arms = {}
    for m in ORDER:
        f = sd / f"{m}.jsonl"
        if f.exists():
            rows = {r["id"]: r for r in jl(f) if r["id"] in refs}
            if set(rows) == set(refs):
                arms[m] = rows
            else:
                print(f"note: {setname}/{m}: {len(rows)} of {len(refs)} ids, left out of '{stratum or setname}'", file=sys.stderr)
    return refs, arms


def utt_counts(ref, row):
    """-> (we, wn, ce, cn) or None for an empty normalised reference. Uses the reference text when it is shipped,
    otherwise the stored counts (whose reference is pinned by ref_norm_sha1 in refs.jsonl)."""
    if ref.get("ref") is not None:
        import export_predictions as EX
        c = EX.counts_D(ref["ref"], row["pieces"])
        if row.get("D") is not None and c is not None:
            assert list(c) == list(row["D"]), f"{row['id']}: stored counts differ from recomputed ones"
        return c
    return row.get("D")


def side_stats(rows):
    hyp = [views.join(r["pieces"]) for r in rows]
    return {"loop_clips": sum(views.has_loop(bench_norm(h).split()) for h in hyp), "empty": sum(not h.strip() for h in hyp),
            "failures": sum(not r.get("ok", True) for r in rows),
            "cap_hit_clips": sum("length" in (r.get("finish") or []) for r in rows)}


def ci(x):
    return [round(float(np.percentile(x, 2.5)), 2), round(float(np.percentile(x, 97.5)), 2)]


def score_group(refs, arms, ref_arm="R16"):
    names = [m for m in ORDER if m in arms]
    C = {m: {} for m in names}
    for k, rf in refs.items():
        for m in names:
            c = utt_counts(rf, arms[m][k])
            if c is not None:
                C[m][k] = c
    scored = sorted(C[names[0]])
    for m in names:
        assert sorted(C[m]) == scored, f"{m}: scored ids differ"
    by = defaultdict(list)
    for k in scored:
        by[refs[k]["stratum"]].append(k)
    rng = np.random.default_rng(SEED)
    tot, per_stratum = None, {}
    for s, ks in sorted(by.items()):
        use_spk = all(refs[k]["speaker"] not in (None, "") for k in ks)
        cl = defaultdict(lambda: np.zeros(4 * len(names)))
        for k in ks:
            c = cl[refs[k]["speaker"] if use_spk else refs[k]["ref_norm_sha1"]]
            for j, m in enumerate(names):
                c[4 * j:4 * j + 4] += C[m][k]
        Mx = np.array(list(cl.values()))
        idx = rng.integers(0, len(Mx), (DRAWS, len(Mx)))
        Ss = np.zeros((DRAWS, Mx.shape[1]))
        for a in range(0, DRAWS, 500):
            Ss[a:a + 500] = Mx[idx[a:a + 500]].sum(axis=1)
        per_stratum[s] = (Ss, Mx.sum(axis=0), len(Mx), "speaker" if use_spk else "sentence")
        tot = Ss if tot is None else tot + Ss
    out = {"n": len(refs), "n_scored": len(scored), "view": "D", "models": {}, "diffs": {}, "strata": {}}
    pt = {}
    for j, m in enumerate(names):
        we, wn, ce, cn = (sum(C[m][k][i] for k in scored) for i in range(4))
        wd = 100 * tot[:, 4 * j] / tot[:, 4 * j + 1]; cd = 100 * tot[:, 4 * j + 2] / tot[:, 4 * j + 3]
        pt[m] = (100 * we / wn, 100 * ce / cn, wd, cd)
        out["models"][m] = {"wer": round(pt[m][0], 2), "cer": round(pt[m][1], 2), "wer_ci95": ci(wd), "cer_ci95": ci(cd),
                            **side_stats([arms[m][k] for k in refs])}
    if ref_arm in pt:
        for m in names:
            if m != ref_arm:
                out["diffs"][f"{m}-{ref_arm}"] = {"wer": round(pt[m][0] - pt[ref_arm][0], 2),
                                                 "wer_ci95": ci(pt[m][2] - pt[ref_arm][2]),
                                                 "cer": round(pt[m][1] - pt[ref_arm][1], 2),
                                                 "cer_ci95": ci(pt[m][3] - pt[ref_arm][3])}
    if len(per_stratum) > 1:
        r0 = names.index(ref_arm) if ref_arm in names else None
        for s, (Ss, P, ncl, by_) in per_stratum.items():
            e = {"clusters": f"{ncl} by {by_}", "wer": {m: round(100 * P[4 * j] / P[4 * j + 1], 2) for j, m in enumerate(names)}}
            if r0 is not None:
                rw = 100 * Ss[:, 4 * r0] / Ss[:, 4 * r0 + 1]
                e["diff_ci95"] = {m: ci(100 * Ss[:, 4 * j] / Ss[:, 4 * j + 1] - rw) for j, m in enumerate(names) if j != r0}
            out["strata"][s] = e
    return out


def full_set(d, setname, refs, arms, ref_arm="R16"):
    """point WER / CER over shipped + removed clips (removed_*.json in the set folder), or None"""
    rem = sorted((Path(d) / setname).glob("removed_*.json"))
    if not rem:
        return None
    R = [json.load(open(f, encoding="utf-8")) for f in rem]
    names = [m for m in ORDER if m in arms and all(m in r["D_totals"] for r in R)]
    out = {"n": len(refs) + sum(r["n"] for r in R), "n_removed": sum(r["n"] for r in R), "models": {}, "diffs": {}}
    pt = {}
    for m in names:
        t = np.zeros(4)
        for k, rf in refs.items():
            c = utt_counts(rf, arms[m][k])
            if c is not None:
                t += c
        for r in R:
            t += r["D_totals"][m]
        pt[m] = (100 * t[0] / t[1], 100 * t[2] / t[3])
        out["models"][m] = {"wer": round(pt[m][0], 2), "cer": round(pt[m][1], 2)}
    if ref_arm in pt:
        for m in names:
            if m != ref_arm:
                out["diffs"][f"{m}-{ref_arm}"] = {"wer": round(pt[m][0] - pt[ref_arm][0], 2),
                                                 "cer": round(pt[m][1] - pt[ref_arm][1], 2)}
    return out


def nospeech(d):
    sd = Path(d) / "nospeech"
    out = {}
    for m in ORDER:
        f = sd / f"{m}.jsonl"
        if not f.exists():
            continue
        rows = jl(f)
        hyp = [r.get("hyp") for r in rows]
        ne = sum(1 for h in hyp if h is not None and h.strip())
        out[m] = {"n": len(rows), "failures": sum(1 for r in rows if not r.get("ok", True) or r.get("hyp") is None),
                  "nonempty": ne, "nonempty_pct": round(100 * ne / len(rows), 2)}
    return out


def check(ours, pub, tol, what):
    bad = []
    for g, e in ours.items():
        if g not in pub:
            continue
        if pub[g].get("n") not in (None, e["n"]):
            if e.get("full_set") and e["full_set"]["n"] == pub[g]["n"]:
                print(f"note: {g}: {e['n']} of {pub[g]['n']} clips shipped; published point WER / CER checked via the "
                      f"removed-row totals ({e['full_set']['n_removed']} clips), intervals not comparable")
                e = dict(e["full_set"], diffs={k: dict(v, wer_ci95=None) for k, v in e["full_set"]["diffs"].items()})
                tol_ci = None
            else:
                print(f"note: {g}: {e['n']} clips here vs {pub[g]['n']} published (subset), not compared")
                continue
        else:
            tol_ci = tol
        for m, x in e["models"].items():
            y = pub[g]["models"].get(m)
            if not y:
                continue
            for k in ("wer", "cer"):
                if abs(x[k] - y[k]) > tol:
                    bad.append(f"{what} {g} {m} {k}: {x[k]} vs published {y[k]}")
        for dk, x in e["diffs"].items():
            y = pub[g]["diffs"].get(dk)
            if not y:
                continue
            for k in ("wer", "cer"):
                if abs(x[k] - y[k]) > tol:
                    bad.append(f"{what} {g} {dk} d{k}: {x[k]} vs published {y[k]}")
            if tol_ci == 0 and x["wer_ci95"] != y["wer_ci95"]:
                bad.append(f"{what} {g} {dk} wer_ci95: {x['wer_ci95']} vs published {y['wer_ci95']}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--check", default=""); ap.add_argument("--check-tug", default="")
    ap.add_argument("--tol", type=float, default=0.0)
    a = ap.parse_args()
    res = {"what": "score_accuracy.py: view D, bnnorm, paired stratified cluster bootstrap (10,000 draws)",
           "labels": LABELS, "groups": {}, "nospeech": nospeech(a.dir)}
    for g, (setname, st) in GROUPS.items():
        refs, arms = load_set(a.dir, setname, st)
        if refs and arms:
            res["groups"][g] = score_group(refs, arms)
            e = res["groups"][g]
            print(f"{g:32s} n={e['n']:5d} " + "  ".join(f"{m} {v['wer']:.2f}" for m, v in e["models"].items()))
            fs = full_set(a.dir, setname, refs, arms) if st is None else None
            if fs:
                e["full_set"] = fs
                print(f"{'  full set incl. removed rows':32s} n={fs['n']:5d} " + "  ".join(f"{m} {v['wer']:.2f}" for m, v in fs["models"].items()))
            for dk, v in e["diffs"].items():
                print(f"{'':32s} {dk:10s} {v['wer']:+.2f} [{v['wer_ci95'][0]:+.2f}, {v['wer_ci95'][1]:+.2f}]")
    print("no-speech non-empty:", {m: f"{v['nonempty']}/{v['n']}" for m, v in res["nospeech"].items()})
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    bad = []
    if a.check:
        pub = json.load(open(a.check, encoding="utf-8"))
        bad += check(res["groups"], pub["accuracy_a6000"], a.tol, "XAB")
        for m, v in res["nospeech"].items():
            y = pub["nospeech_a6000"].get(m)
            if y and v["n"] != y["n"]:
                print(f"note: no-speech {m}: {v['n']} clips here vs {y['n']} published (subset): compare with compare_hyps.py")
            elif y and v["nonempty"] != y["nonempty"]:
                bad.append(f"XAB no-speech {m}: {v['nonempty']}/{v['n']} vs published {y['nonempty']}/{y['n']}")
    if a.check_tug:
        pub = json.load(open(a.check_tug, encoding="utf-8"))
        for k, arm in (("kaggle_valid_tugsmall", "TW"), ("kaggle_valid_tugsmall", "THF"), ("kaggle_valid_tugsmall", "TC4")):
            tk = {"TW": "tug_wv", "THF": "tug_hf_b4", "TC4": "tug_ct2b4"}[arm]
            g = res["groups"].get(k)
            p = pub.get(k, {})
            if not g or tk not in p or "stats" not in p[tk]:
                continue
            ours_w, pub_w = g["models"][arm]["wer"], round(p[tk]["stats"]["pooled_wer"], 2)
            ours_r, pub_r = g["models"]["R16"]["wer"], round(p["rumble"]["pooled_wer"], 2)
            dci = g["diffs"][f"{arm}-R16"]["wer_ci95"]; pci = [round(x, 2) for x in p[tk]["boot_vs_rumble"]["pooled"]["ci95"]]
            for lab, x, y in (("wer", ours_w, pub_w), ("rumble wer", ours_r, pub_r)):
                if abs(x - y) > a.tol:
                    bad.append(f"TUG {k} {arm} {lab}: {x} vs published {y}")
            if a.tol == 0 and dci != pci:
                bad.append(f"TUG {k} {arm} diff ci95: {dci} vs published {pci}")
    if a.check or a.check_tug:
        print("CHECK:", "OK, every compared number matches" if not bad else f"{len(bad)} differences")
        for b in bad:
            print("  ", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
