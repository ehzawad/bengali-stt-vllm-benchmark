"""Compare your decode with the published one, utterance by utterance (works without reference text).

    python compare_hyps.py --published ../results/per_utterance/cm_mucs_blind/R16.jsonl --mine MY/cm_mucs_blind/R16.jsonl
    python compare_hyps.py --published-dir ../results/per_utterance --mine-dir MY_EXPORT [--sets svq,mixed_panel,...]

Both files are export_predictions.py output. Reported per set and model: ids in common, % of utterances whose view-D
hypothesis text is identical after normalisation, and the WER of your view-D text scored against the published
view-D text (0 = identical decodes). GPU-to-GPU bf16 drift seen on our own runs: 92-100 % identical transcripts and
0.0-0.8 WER between the two texts, with corpus WER moving by at most about 0.4.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import jiwer

import views
from bnnorm import normalize


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}


def compare(pub_p, mine_p):
    P, M = load(pub_p), load(mine_p)
    ids = sorted(set(P) & set(M))
    if not ids:
        return None
    same, e, n = 0, 0, 0
    for k in ids:
        a = normalize(P[k]["hyp"] if "hyp" in P[k] else views.join(P[k]["pieces"]))
        b = normalize(M[k]["hyp"] if "hyp" in M[k] else views.join(M[k]["pieces"]))
        same += a == b
        if a:
            o = jiwer.process_words([a], [b if b else "*"])
            e += o.substitutions + o.deletions + o.insertions; n += len(a.split())
        elif b:
            e += len(b.split())
    return {"published": len(P), "mine": len(M), "common": len(ids), "identical_pct": round(100 * same / len(ids), 2),
            "wer_vs_published_text": round(100 * e / max(1, n), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--published"); ap.add_argument("--mine")
    ap.add_argument("--published-dir"); ap.add_argument("--mine-dir"); ap.add_argument("--sets", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = {}
    if a.published and a.mine:
        res["single"] = compare(a.published, a.mine)
    else:
        sets = a.sets.split(",") if a.sets else sorted(os.listdir(a.mine_dir))
        for s in sets:
            for f in sorted(glob.glob(f"{a.mine_dir}/{s}/*.jsonl")):
                arm = Path(f).stem
                pub = Path(a.published_dir) / s / f"{arm}.jsonl"
                if arm == "refs" or not pub.exists():
                    continue
                res[f"{s}/{arm}"] = compare(pub, f)
    for k, v in res.items():
        print(f"{k:28s} {v}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
