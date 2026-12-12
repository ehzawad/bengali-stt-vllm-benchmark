"""Accuracy decodes for CTC models: one model per process, batch 1, every clip through the same audio path as
decode_accuracy.py.

    python decode_ctc.py --kind nemo_ctc|wav2vec2_ctc --model DIR_FILE_OR_ID --out OUTDIR --label L
                         --part KEY=manifest1.jsonl[,manifest2.jsonl ...] [--part ...] [--nospeech MANIFEST]
                         [--device cpu|cuda] [--threads N] [--limit N] [--keep-special]

Audio path (identical for every model): bench_run.transcribe_clip = asr_core.load_audio (soundfile float32, downmix,
NaN scrub, 16 kHz) -> asr_core.chunks (pieces <= 25 s, cut in the quietest 10-ms frame of the last 2 s before each
boundary) -> PCM16 WAV staging -> model, one piece at a time -> piece texts joined with spaces.
Backends:
  nemo_ctc      NeMo CTC checkpoint (.nemo file or Hugging Face id; a hybrid RNN-T/CTC checkpoint uses its CTC head):
                greedy CTC, decoding strategy greedy_batch (NeMo's batched implementation; for CTC it returns the same
                text as greedy), model.transcribe(paths, batch_size=1) exactly as asr_core.decode calls it. Checked
                with hishab/titu_stt_bn_fastconformer: its model-card example reproduces word for word.
  wav2vec2_ctc  transformers Wav2Vec2ForCTC folder: processor (per-clip feature normalisation) -> fp32 logits ->
                argmax -> processor.batch_decode (merge repeats, drop blanks, word delimiter -> space); no language
                model. Checked with the Kaggle model nischaydnk/bengali-wav2vec2-finetuned (Hugging Face folder layout).
Special-token markers in a decoded piece ('<unk>', '<s>', '</s>', SentencePiece's U+2047 unknown mark) become a word
boundary, like punctuation under the scorer's normaliser; --keep-special keeps them. The wav2vec2 checkpoint above ends
nearly every piece with '<unk>' where the text would have punctuation, so kept markers turn the last word of every
piece into an error. Both texts are stored per piece ("text", "raw").
CTC has no generation cap: finish = "stop" for every piece. A failing clip = empty hypothesis kept in the denominator.
Output: OUTDIR/dev_<KEY>/predictions.json + run_meta.json in decode_accuracy.py's layout (resumable: a finished part is
skipped). Convert with export_predictions.py, score with score_accuracy.py (or score_extra.py for the added sets).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("USE_HUB_KERNELS", "0")     # transformers 5: do not fetch optional hub kernels
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

import bench_run as BR  # noqa: E402  (public harness, unchanged)
import bench_run_set as BRS  # noqa: E402  (sha256_file)
from decode_accuracy import dev_rows, nospeech_rows  # noqa: E402  (same manifest readers)

SPECIAL = re.compile(r"<unk>|<s>|</s>|⁇")


def clean(t):
    return " ".join(SPECIAL.sub(" ", t).split())


class _Base:
    keep_special = False

    def _finish(self, raws, durs):
        self.finish_reasons, self.pieces, out = [], [], []
        for raw, dur in zip(raws, durs):
            text = raw if self.keep_special else clean(raw)
            self.finish_reasons.append("stop")
            self.pieces.append(dict(text=text, raw=raw, finish="stop", dur=round(dur, 4)))
            out.append(SimpleNamespace(text=text))
        return out


class NemoCTC(_Base):
    def __init__(self, model, device):
        import nemo.collections.asr as nemo_asr
        from nemo.utils import logging as nemo_logging
        from omegaconf import open_dict
        nemo_logging.setLevel(nemo_logging.ERROR)      # one transcribe() per clip: keep NeMo's per-call notices quiet
        M = nemo_asr.models.ASRModel
        m = M.restore_from(model, map_location=device) if str(model).endswith(".nemo") else \
            M.from_pretrained(model, map_location=device)
        self.m = m.eval()
        hybrid = hasattr(m, "cur_decoder")
        dc = m.cfg.aux_ctc.decoding if hybrid else m.cfg.decoding
        with open_dict(dc):
            dc.strategy = "greedy_batch"
        m.change_decoding_strategy(decoding_cfg=dc, verbose=False, **({"decoder_type": "ctc"} if hybrid else {}))
        self.desc = {"class": type(m).__name__, "hybrid": hybrid, "decoder": "ctc", "strategy": "greedy_batch"}

    def transcribe(self, paths, batch_size=1, verbose=False):
        paths = [str(p) for p in paths]
        with torch.inference_mode():
            r = self.m.transcribe(paths, batch_size=1, verbose=False, num_workers=0)
        r = r[0] if isinstance(r, tuple) else r
        raws = [(h.text if hasattr(h, "text") else str(h)).strip() for h in r]
        return self._finish(raws, [len(BR._read_staged(p)) / 16000 for p in paths])


class Wav2Vec2CTC(_Base):
    def __init__(self, model, device):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.dev = device
        self.proc = Wav2Vec2Processor.from_pretrained(model)
        self.m = Wav2Vec2ForCTC.from_pretrained(model, torch_dtype=torch.float32).to(device).eval()
        self.desc = {"class": "Wav2Vec2ForCTC", "decoding": "greedy CTC (argmax), processor.batch_decode, no LM"}

    def transcribe(self, paths, batch_size=1, verbose=False):
        raws, durs = [], []
        for p in paths:
            wav = BR._read_staged(p)
            f = self.proc(wav, sampling_rate=16000, return_tensors="pt")
            am = f.get("attention_mask")
            with torch.inference_mode():
                logits = self.m(f.input_values.to(self.dev), attention_mask=am.to(self.dev) if am is not None else None).logits
            raws.append(self.proc.batch_decode(logits.argmax(-1).cpu())[0].strip())
            durs.append(len(wav) / 16000)
        return self._finish(raws, durs)


def run_set(be, rows, d, meta_extra, tag):
    if (d / "run_meta.json").exists():
        print(f"[{tag}] done already, skipped", flush=True); return 0
    bad = [r["path"] for r in rows if "sha256" in r and BRS.sha256_file(r["path"]) != r["sha256"]]
    if bad:
        print(f"[{tag}] REFUSING, {len(bad)} files differ from the manifest sha256", flush=True); return 5
    d.mkdir(parents=True, exist_ok=True)
    t_start, t0, preds, failures = time.strftime("%F %T"), time.time(), [], 0
    for i, r in enumerate(rows):
        try:
            (txt, npieces, forced), err = BR.transcribe_clip(be, Path(r["path"])), None
        except Exception as e:                           # failure => empty hypothesis, kept
            txt, npieces, forced, err = "", 0, 0, f"{type(e).__name__}: {e}"
            failures += 1
            be.finish_reasons, be.pieces = [], []
        preds.append({"file": r["file"], "utt_id": r.get("utt_id"), "split": r["split"], "stratum": r.get("stratum"),
                      "speaker": r.get("speaker"), "reference": r["reference"], "raw_reference": r["raw_reference"],
                      "duration": r.get("duration"), "ok": err is None, "transcript": txt, "error": err,
                      "n_pieces": npieces, "forced_cuts": forced, "finish_reasons": list(be.finish_reasons),
                      "pieces": list(be.pieces)})
        if (i + 1) % 500 == 0:
            print(f"  [{tag}] {i + 1}/{len(rows)}", flush=True)
    meta = {**meta_extra, "n": len(preds), "failures": failures, "pieces": sum(len(p["pieces"]) for p in preds),
            "pieces_with_special_markers": sum(x["raw"] != x["text"] for p in preds for x in p["pieces"]),
            "batch_size": 1, "seconds": round(time.time() - t0, 1), "start": t_start, "end": time.strftime("%F %T")}
    (d / "predictions.json").write_text(json.dumps(preds, ensure_ascii=False, indent=1))
    (d / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[{tag}] n={len(preds)} failures={failures} pieces={meta['pieces']} "
          f"with special markers={meta['pieces_with_special_markers']} {meta['seconds']} s", flush=True)
    return 0


def versions():
    out = {"torch": torch.__version__}
    for k in ("nemo", "transformers"):
        try:
            out[k] = __import__(k).__version__
        except Exception:  # noqa: BLE001
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["nemo_ctc", "wav2vec2_ctc"])
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--label", required=True)
    ap.add_argument("--part", action="append", default=[], help="KEY=manifest1,manifest2,...")
    ap.add_argument("--nospeech", default="", help="no-speech manifest (decoded through the same per-clip loop)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--keep-special", action="store_true", help="keep <unk> / <s> / </s> markers in the text")
    ap.add_argument("--limit", type=int, default=0, help="smoke tests: first N rows per part")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    be = (NemoCTC if a.kind == "nemo_ctc" else Wav2Vec2CTC)(a.model, a.device)
    be.keep_special = a.keep_special
    out, rc = Path(a.out), 0
    base = {"label": a.label, "kind": a.kind, "model": a.model, "backend": be.desc, "device": a.device, "dtype": "fp32",
            "special_markers": "kept" if a.keep_special else "word boundary", "cap_rule": "none (CTC)",
            "decoding": "greedy", **versions()}
    for key, mans in (p.split("=", 1) for p in a.part):
        mans = mans.split(",")
        rows = dev_rows(mans)
        rows = rows[:a.limit] if a.limit else rows
        extra = {**base, "manifests": [Path(m).name for m in mans],
                 "manifests_sha256": [hashlib.sha256(Path(m).read_bytes()).hexdigest() for m in mans]}
        rc = max(rc, run_set(be, rows, out / f"dev_{key}", extra, f"{a.label} {key}"))
    if a.nospeech:
        rows = nospeech_rows(a.nospeech)
        rows = rows[:a.limit] if a.limit else rows
        rc = max(rc, run_set(be, rows, out / "dev_nospeech", {**base, "manifests": [Path(a.nospeech).name]},
                             f"{a.label} nospeech"))
    return rc


if __name__ == "__main__":
    sys.exit(main())
