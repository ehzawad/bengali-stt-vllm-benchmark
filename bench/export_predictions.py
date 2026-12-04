"""Convert decoder output (predictions.json of decode_accuracy.py, or the no-speech jsonl of decode_nospeech.py) into the
per-utterance files that score_accuracy.py reads and that results/per_utterance/ ships.

    python export_predictions.py --set svq --arm R16 --pred OUT/R16/dev_svq/predictions.json --out results/per_utterance
                                 [--strata cm_spring] [--no-ref-text] [--hash-speakers]

Writes <out>/<set>/<arm>.jsonl, one row per utterance:
    {"id", "stratum", "speaker", "ok", "finish": [...per piece], "pieces": [...raw text per 25-s piece],
     "D": [word errors, ref words, char errors, ref chars]}      (view-D counts against the normalised reference)
and <out>/<set>/refs.jsonl (written once per set, checked identical for every arm):
    {"id", "stratum", "speaker", "ref" (raw reference text, or null with --no-ref-text), "ref_norm_sha1", "wn", "cn"}
--no-ref-text is used for test sets whose licence does not allow redistributing reference text: the counts stay, so
WER/CER and the bootstrap intervals can still be recomputed, but the text cannot be read back.
--hash-speakers replaces speaker ids by a 12-hex sha1 (the bootstrap only needs them as cluster labels).
For --set nospeech the input is a list of {"id", "hyp"} rows (or predictions.json) and only id / stratum / hyp / ok are kept.
"""
import argparse
import hashlib
import json
from pathlib import Path

import jiwer

import views
from bnnorm import normalize


def sha1(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def counts_D(raw_ref, pieces):
    r = normalize(raw_ref)
    if not r:
        return None
    h = normalize(views.join(pieces))
    o = jiwer.process_words([r], [h if h else "*"])
    c = jiwer.process_characters([r], [h if h else "*"])
    return [o.substitutions + o.deletions + o.insertions, len(r.split()), c.substitutions + c.deletions + c.insertions, len(r)]


def load_rows(p):
    p = Path(p)
    if p.suffix == ".jsonl":
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    d = json.load(open(p, encoding="utf-8"))
    return d["predictions"] if isinstance(d, dict) else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--arm", required=True)
    ap.add_argument("--pred", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--strata", default="", help="keep only these strata (comma list)")
    ap.add_argument("--id-prefix", default="", help="keep only ids with this prefix")
    ap.add_argument("--no-ref-text", action="store_true"); ap.add_argument("--hash-speakers", action="store_true")
    ap.add_argument("--set-stratum", default="", help="overwrite the stratum of every row")
    a = ap.parse_args()
    rows = load_rows(a.pred)
    keep = set(filter(None, a.strata.split(",")))
    out = Path(a.out) / a.set
    out.mkdir(parents=True, exist_ok=True)
    if a.set == "nospeech":
        with open(out / f"{a.arm}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                hyp = r.get("hyp") if "hyp" in r else r.get("transcript")
                f.write(json.dumps({"id": r.get("id") or r.get("utt_id"), "stratum": r.get("kind") or r.get("stratum"),
                                    "ok": r.get("ok", True) and hyp is not None, "hyp": hyp}, ensure_ascii=False) + "\n")
        return 0
    refs, arm_rows = [], []
    for p in rows:
        st = a.set_stratum or p.get("stratum") or "all"
        if keep and p.get("stratum") not in keep:
            continue
        if a.id_prefix and not p["utt_id"].startswith(a.id_prefix):
            continue
        spk = p.get("speaker")
        if a.hash_speakers and spk not in (None, ""):
            spk = sha1(str(spk))[:12]
        pieces = [x["text"] for x in p.get("pieces") or []]
        if not pieces and p.get("transcript"):
            pieces = [p["transcript"]]
        rn = normalize(p["raw_reference"])
        refs.append({"id": p["utt_id"], "stratum": st, "speaker": spk,
                     "ref": None if a.no_ref_text else p["raw_reference"], "ref_norm_sha1": sha1(rn),
                     "wn": len(rn.split()), "cn": len(rn)})
        arm_rows.append({"id": p["utt_id"], "stratum": st, "speaker": spk, "ok": bool(p.get("ok", True)),
                         "finish": list(p.get("finish_reasons") or []), "pieces": pieces,
                         "D": counts_D(p["raw_reference"], pieces)})
    rf = out / "refs.jsonl"
    if rf.exists():
        old = {r["id"]: r for r in map(json.loads, open(rf, encoding="utf-8"))}
        new = {r["id"]: r for r in refs}
        assert set(old) == set(new), f"{a.arm}: utterance ids differ from {rf}"
        bad = [k for k in new if old[k]["ref_norm_sha1"] != new[k]["ref_norm_sha1"]]
        assert not bad, f"{a.arm}: {len(bad)} references differ from {rf}"
    else:
        with open(rf, "w", encoding="utf-8") as f:
            for r in sorted(refs, key=lambda r: r["id"]):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / f"{a.arm}.jsonl", "w", encoding="utf-8") as f:
        for r in sorted(arm_rows, key=lambda r: r["id"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{a.set}/{a.arm}: {len(arm_rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
