"""Faithfulness check of the Whisper decodes against the 1st-place Kaggle notebook's own inference recipe: Hugging Face
transformers, float32 weights, language bn, task transcribe, num_beams 4, max_length 260, then the notebook's
fix_repetition(text, 8) (its punctuation model only adds characters the scorer strips). Only clips <= 20 s are used, so
the notebook's 20.1-s pipeline chunking is a no-op (one window per clip). Batch 8 (fixed 30-s log-mels, so batching does
not change the beam search). Output: OUTDIR/dev_<KEY>/predictions.json in decode_accuracy.py's layout (one piece per clip).

    python decode_whisper_hf.py --model DIR --out OUTDIR --part KEY=manifest1.jsonl[,manifest2.jsonl]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_core  # noqa: E402
from decode_accuracy import dev_rows  # noqa: E402


def fix_repetition(text, max_count):   # verbatim from the Kaggle notebook
    uniq_word_counter = {}
    words = text.split()
    for word in text.split():
        if word not in uniq_word_counter:
            uniq_word_counter[word] = 1
        else:
            uniq_word_counter[word] += 1
    for word, count in uniq_word_counter.items():
        if count > max_count:
            words = [w for w in words if w != word]
    text = " ".join(words)
    return text


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--part", action="append", required=True); ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    import transformers
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(a.model)
    m = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32).to("cuda").eval()
    gc = m.generation_config            # the checkpoint ships a pre-multilingual generation config: add the ids
    gc.lang_to_id = {"<|bn|>": 50302}; gc.task_to_id = {"transcribe": 50359, "translate": 50358}
    gc.no_timestamps_token_id = 50363; gc.is_multilingual = True; gc.forced_decoder_ids = None
    for spec in a.part:
        key, mans = spec.split("=", 1); mans = mans.split(",")
        d = Path(a.out) / f"dev_{key}"
        if (d / "run_meta.json").exists():
            print("done already", d); continue
        rows = [r for r in dev_rows(mans) if (r.get("duration") or 99) <= 20.0]
        preds, t0 = [], time.time()
        for i in range(0, len(rows), a.bs):
            ch = rows[i:i + a.bs]
            wavs = [asr_core.load_audio(r["path"])[0] for r in ch]
            f = proc(wavs, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float32)
            with torch.inference_mode():
                ids = m.generate(f, language="bn", task="transcribe", num_beams=4, max_length=260)
            txt = proc.batch_decode(ids, skip_special_tokens=True)
            for r, t, seq in zip(ch, txt, ids):
                raw = t.strip(); fx = fix_repetition(raw, 8)
                n = int((seq != gc.pad_token_id).sum())
                preds.append({"file": r["file"], "utt_id": r["utt_id"], "split": r["split"], "stratum": r["stratum"],
                              "speaker": r["speaker"], "reference": r["reference"], "raw_reference": r["raw_reference"],
                              "duration": r["duration"], "ok": True, "transcript": fx, "transcript_raw": raw,
                              "n_pieces": 1, "forced_cuts": 0, "finish_reasons": ["length" if n >= 260 else "stop"],
                              "pieces": [{"text": fx, "ntok": n, "finish": "length" if n >= 260 else "stop", "cap": 260}]})
        d.mkdir(parents=True, exist_ok=True)
        (d / "predictions.json").write_text(json.dumps(preds, ensure_ascii=False, indent=1))
        (d / "run_meta.json").write_text(json.dumps({"model": a.model, "manifests": [Path(x).name for x in mans],
            "manifests_sha256": [hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in mans], "n": len(preds),
            "rule": "clips <= 20 s only", "decoding": "HF transformers fp32, language bn, task transcribe, num_beams 4, "
            "max_length 260, batch 8, fix_repetition(8) (Kaggle notebook)", "transformers": transformers.__version__,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "wall_s": round(time.time() - t0, 1)}, indent=1))
        print(f"[{key}] n={len(preds)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
