"""score_accuracy.py (unchanged) with the added sets and arms, and a chosen reference arm for the paired differences.

    python score_extra.py --dir PER_UTT --out scores.json [--ref-arm R16] [--arms CODE:label ...] [--make-nodigit]

Registers in score_accuracy's tables (its scoring code is not touched):
  groups  'FLEURS bn_in test' (folder fleurs) and 'FLEURS bn_in test, references without digits' (folder
          fleurs_nodigit, the 733 recordings whose normalised reference has no digit)
  arms    CTN ehzawad/cohere-transcribe-2.0-nano-bn, CT2 ehzawad/cohere-transcribe-2.0-bn,
          FC hishab/titu_stt_bn_fastconformer (decode_ctc.py nemo_ctc),
          W2V nischaydnk/bengali-wav2vec2-finetuned, Kaggle (decode_ctc.py wav2vec2_ctc); more with --arms CODE:label
Then every group with a refs.jsonl under --dir is scored with score_accuracy.score_group(refs, arms, ref_arm), i.e. the
same normaliser, view-D collapse, seed and 10,000-draw paired stratified cluster bootstrap as the published numbers
(the resampled clusters do not depend on which arms are scored, so per-model intervals equal an R16-referenced run).
FLEURS has no speaker ids: its clusters are the normalised reference sentences (each sentence is read by 1-3 speakers).
--make-nodigit writes PER_UTT/fleurs_nodigit/ from PER_UTT/fleurs/ (refs and every arm file restricted to those ids).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_accuracy as S  # noqa: E402
from bnnorm import normalize  # noqa: E402

ARMS = {"CTN": "ehzawad/cohere-transcribe-2.0-nano-bn", "CT2": "ehzawad/cohere-transcribe-2.0-bn",
        "FC": "hishab/titu_stt_bn_fastconformer, greedy CTC", "W2V": "nischaydnk/bengali-wav2vec2-finetuned (Kaggle), greedy CTC"}
GROUPS = {"FLEURS bn_in test": ("fleurs", None), "FLEURS bn_in test, references without digits": ("fleurs_nodigit", None)}
DIGIT = re.compile(r"[0-9০-৯]")


def make_nodigit(d):
    src, dst = Path(d) / "fleurs", Path(d) / "fleurs_nodigit"
    refs = [json.loads(l) for l in open(src / "refs.jsonl", encoding="utf-8")]
    keep = {r["id"] for r in refs if r.get("ref") is not None and not DIGIT.search(normalize(r["ref"]))}
    dst.mkdir(exist_ok=True)
    for f in sorted(src.glob("*.jsonl")):
        rows = [l for l in open(f, encoding="utf-8") if l.strip() and json.loads(l)["id"] in keep]
        (dst / f.name).write_text("".join(rows), encoding="utf-8")
    print(f"fleurs_nodigit: {len(keep)} of {len(refs)} references without digits")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ref-arm", default="R16"); ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--make-nodigit", action="store_true")
    a = ap.parse_args()
    for k, lab in list(ARMS.items()) + [x.split(":", 1) for x in a.arms]:
        if k not in S.ORDER:
            S.ORDER.append(k)
        S.LABELS[k] = lab
    S.GROUPS.update(GROUPS)
    if a.make_nodigit:
        make_nodigit(a.dir)
    res = {"what": f"score_accuracy.score_group, unchanged; view D, bnnorm, paired stratified cluster bootstrap "
                   f"(10,000 draws); paired differences vs {a.ref_arm}", "labels": S.LABELS, "groups": {},
           "nospeech": S.nospeech(a.dir)}
    for g, (setname, st) in S.GROUPS.items():
        refs, arms = S.load_set(a.dir, setname, st)
        if not (refs and arms):
            continue
        e = res["groups"][g] = S.score_group(refs, arms, ref_arm=a.ref_arm)
        print(f"{g:46s} n={e['n']:5d} " + "  ".join(f"{m} {v['wer']:.2f}/{v['cer']:.2f}" for m, v in e["models"].items()))
        for dk, v in e["diffs"].items():
            print(f"{'':46s} {dk:12s} WER {v['wer']:+.2f} [{v['wer_ci95'][0]:+.2f}, {v['wer_ci95'][1]:+.2f}]  "
                  f"CER {v['cer']:+.2f} [{v['cer_ci95'][0]:+.2f}, {v['cer_ci95'][1]:+.2f}]")
    print("no-speech non-empty:", {m: f"{v['nonempty']}/{v['n']}" for m, v in res["nospeech"].items()})
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
