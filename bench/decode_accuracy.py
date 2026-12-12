"""Accuracy decodes: ONE model, one GPU, batch 1, every clip through the same audio path.

    python decode_accuracy.py --kind rumble|voxtral|whisper_vllm|whisper_ct2 --model DIR --out OUTDIR --label L
                              --part KEY=manifest1.jsonl[,manifest2.jsonl ...] [--part ...] [--beam 4] [--ct2-gate]
                              [--nospeech MANIFEST] [--limit N]

Audio path (identical for every model): bench_run.transcribe_clip from the public bengali-asr-benchmark harness =
asr_core.load_audio (soundfile float32, downmix, NaN scrub, 16 kHz resample) -> asr_core.chunks (pieces <= 25 s, cut in
the quietest 10-ms frame of the last 2 s before each boundary) -> PCM16 WAV staging round trip -> model, piece by piece
-> pieces joined with spaces. Every model therefore reads exactly the same pieces.
Backends (the published settings; engines are vLLM 0.34 unless noted):
  rumble       ehzawad/Rumble-2-Flash-bn[-FP8]: bench_run.RumbleVLLMBackend engine (gpu util 0.85, max_model_len 4096,
               max_num_seqs 8, seed 0) and prompt (system <nodigits><nofiller><verbatim>, "language Bengali<asr_text>"),
               greedy; per-piece cap max_tokens = ceil(1.313 * (4 + 5.025 * piece_seconds)) (the model card's duration
               guard; it only binds on a runaway loop); special tokens stripped, text after <asr_text> kept.
  voxtral      ehzawad/Voxtral-Mini-Slim-bn[-NVFP4]: bench_run.VoxtralVLLMBackend (tokenizer / config / load format
               mistral, max_model_len 2048, max_num_seqs 8, gpu util 0.85), request = mistral_common
               encode_transcription(language="bn"), greedy, max_tokens 500 per piece.
  whisper_vllm bengaliAI/tugstugi_bengaliai-asr_whisper-medium on vLLM (bf16): decoder prompt
               <|startoftranscript|><|bn|><|transcribe|><|notimestamps|>, audio on the encoder, greedy, max_tokens 444
               (448 decoder positions - 4 prompt tokens), gpu util 0.85, max_num_seqs 8, seed 0.
  whisper_ct2  the same checkpoint converted to CTranslate2 float16 (faster-whisper 1.2.1 / CTranslate2 4.9.1), language
               bn, task transcribe, temperature 0 only (no fallback), no timestamps, no VAD, no previous-text
               conditioning, no no-speech gating (unless --ct2-gate = faster-whisper's default 0.6 / -1.0 thresholds),
               --beam 1 or 4 (the 1st-place Kaggle notebook used 4), max_new_tokens 444.
The repetition collapse of view D is applied at scoring time (views.py), to every model alike.
Per part: sha256 of every audio file checked when the manifest has one, refuses to start if another process is on the
GPU, one discarded warm-up clip, every clip once, timed between CUDA synchronisations, a failing clip = empty hypothesis
kept in the denominator; per piece the text, generated token count, finish reason and cap are stored.
Output: OUTDIR/dev_<KEY>/predictions.json + run_meta.json (resumable: a finished part is skipped). Convert with
export_predictions.py, score with score_accuracy.py.
Manifest rows (jsonl): id, audio_filepath (or audio/path), text (reference), optional speaker, duration, stratum, sha256.
With several manifests in one part, the stratum of a row is the manifest's file stem (e.g. svq_bn_bd_clean).
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_run as BR  # noqa: E402  (public harness, unchanged)
import bench_run_set as BRS  # noqa: E402  (foreign_compute_apps, sha256_file)

WPS, SLACK, PROTOCOL_CAP, TPW = 5.025, 4.0, 500, 1.313
PROMPT_W = "<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>"


def first(r, *keys):
    for k in keys:
        if r.get(k) not in (None, ""):
            return r[k]
    return None


def dev_rows(manifests):
    rows = []
    for m in manifests:
        panel = Path(m).stem
        for line in open(m, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            rid = first(r, "id", "utt_id", "key")
            path = first(r, "audio", "audio_filepath", "path", "file", "wav")
            text = first(r, "text", "ref", "reference", "raw_reference", "sentence", "transcript")
            assert rid and path and text is not None, f"{m}: row without id/audio/text: {list(r)}"
            stratum = first(r, "stratum") or (panel if len(manifests) > 1 else first(r, "subset", "dataset", "source")) or "all"
            row = dict(file=str(rid), utt_id=str(rid), split="dev", stratum=str(stratum),
                       speaker=first(r, "speaker", "speaker_id", "spk", "client_id"), reference=text,
                       raw_reference=text, duration=r.get("duration"), path=str(path))
            if r.get("sha256"):
                row["sha256"] = r["sha256"]
            rows.append(row)
    ids = [r["utt_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    return rows


def nospeech_rows(manifest):
    rows = []
    for l in open(manifest, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            rows.append(dict(file=r["id"], utt_id=r["id"], split="dev", stratum=r["kind"], speaker=None, reference="",
                             raw_reference="", duration=r["duration"], path=r["audio_filepath"]))
    return rows


# ------------------------------------------------------------------------------------------------ backends
class RumbleDeploy(BR.RumbleVLLMBackend):
    def transcribe(self, paths, batch_size=1, verbose=False):
        from vllm import SamplingParams
        out, self.finish_reasons, self.pieces = [], [], []
        for p in paths:
            wav = BR._read_staged(p)
            dur = len(wav) / 16000
            cap = math.ceil(TPW * (SLACK + WPS * dur))
            sp = SamplingParams(temperature=0.0, max_tokens=cap, skip_special_tokens=False)
            o = self.llm.generate([{"prompt": self.PROMPT, "multi_modal_data": {"audio": (wav, 16000)}}], sp,
                                  use_tqdm=False)[0].outputs[0]
            self.finish_reasons.append(o.finish_reason)
            text = self.special.sub("", o.text.split("<asr_text>")[-1]).strip()      # as RumbleVLLMBackend
            self.pieces.append(dict(text=text, ntok=len(o.token_ids), finish=o.finish_reason, cap=cap, dur=round(dur, 4)))
            out.append(SimpleNamespace(text=text))
        return out


class VoxtralDeploy(BR.VoxtralVLLMBackend):
    def transcribe(self, paths, batch_size=1, verbose=False):
        from vllm import SamplingParams
        out, self.finish_reasons, self.pieces = [], [], []
        for p in paths:
            wav = BR._read_staged(p)
            dur = len(wav) / 16000
            sp = SamplingParams(temperature=0.0, max_tokens=PROTOCOL_CAP)
            a = self.audio(wav, 16000, format="wav")                                  # as VoxtralVLLMBackend
            tok = self.instruct.encode_transcription(
                self.request(model=self.model, audio=a.to_base64(a.format), language="bn"))
            o = self.llm.generate([{"prompt_token_ids": tok.tokens,
                                    "multi_modal_data": {"audio": [(x.audio_array, 16000) for x in tok.audios]}}],
                                  sp, use_tqdm=False)[0].outputs[0]
            self.finish_reasons.append(o.finish_reason)
            text = o.text.strip()
            self.pieces.append(dict(text=text, ntok=len(o.token_ids), finish=o.finish_reason, cap=PROTOCOL_CAP,
                                    dur=round(dur, 4)))
            out.append(SimpleNamespace(text=text))
        return out


class WhisperVLLM:
    def __init__(self, model, util=0.85, max_num_seqs=8, **kw):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=model, gpu_memory_utilization=util, max_model_len=448, max_num_seqs=max_num_seqs,
                       limit_mm_per_prompt={"audio": 1}, seed=0)
        self.sp = SamplingParams(temperature=0.0, max_tokens=448 - 4)
        self.finish_reasons, self.pieces = [], []

    def transcribe(self, paths, batch_size=1, verbose=False):
        out, self.finish_reasons, self.pieces = [], [], []
        for p in paths:
            wav = BR._read_staged(p)
            prompt = {"encoder_prompt": {"prompt": "", "multi_modal_data": {"audio": (wav, 16000)}},
                      "decoder_prompt": PROMPT_W}
            o = self.llm.generate([prompt], self.sp, use_tqdm=False)[0].outputs[0]
            text = o.text.strip()
            self.finish_reasons.append(o.finish_reason)
            self.pieces.append(dict(text=text, ntok=len(o.token_ids), finish=o.finish_reason, cap=444,
                                    dur=round(len(wav) / 16000, 4)))
            out.append(SimpleNamespace(text=text))
        return out


class CT2Whisper:
    def __init__(self, model, beam=1, gate=False, **kw):
        from faster_whisper import WhisperModel
        self.m = WhisperModel(model, device="cuda", compute_type="float16")
        self.max_new = 444
        self.kw = dict(language="bn", task="transcribe", beam_size=beam, temperature=0.0, condition_on_previous_text=False,
                       without_timestamps=True, vad_filter=False, max_new_tokens=self.max_new)
        if not gate:
            self.kw.update(no_speech_threshold=None, log_prob_threshold=None, compression_ratio_threshold=None)
        self.finish_reasons, self.pieces = [], []

    def transcribe(self, paths, batch_size=1, verbose=False):
        out, self.finish_reasons, self.pieces = [], [], []
        for p in paths:
            wav = BR._read_staged(p)
            segs = list(self.m.transcribe(wav, **self.kw)[0])
            text = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
            ntok = sum(len(s.tokens) for s in segs)
            fin = "length" if ntok >= self.max_new else "stop"          # estimate: token count reached the cap
            self.finish_reasons.append(fin)
            self.pieces.append(dict(text=text, ntok=ntok, finish=fin, cap=self.max_new, dur=round(len(wav) / 16000, 4),
                                    no_speech_prob=[round(float(s.no_speech_prob), 4) for s in segs]))
            out.append(SimpleNamespace(text=text))
        return out


# ------------------------------------------------------------------------------------------------ per-part loop
def run_set(be, rows, d, meta_extra, tag, cuda_sync=True):
    if (d / "run_meta.json").exists():
        print(f"[{tag}] done already, skipped", flush=True); return 0
    bad = [r["path"] for r in rows if "sha256" in r and BRS.sha256_file(r["path"]) != r["sha256"]]
    if bad:
        print(f"[{tag}] REFUSING, {len(bad)} files differ from the manifest sha256", flush=True); return 5
    foreign = BRS.foreign_compute_apps()
    if foreign:
        print(f"[{tag}] REFUSING: another compute process is on this GPU: {foreign}", flush=True); return 4
    if cuda_sync:
        import torch
        sync = torch.cuda.synchronize
    else:                                   # CTranslate2 calls return after the GPU work is done
        sync = lambda: None  # noqa: E731
    d.mkdir(parents=True, exist_ok=True)
    BR.transcribe_clip(be, Path(rows[0]["path"]))       # warm-up, discarded
    sync()
    t_start, preds, times, failures = time.strftime("%F %T"), [], [], 0
    for i, r in enumerate(rows):
        sync()
        t0 = time.perf_counter()
        try:
            (txt, npieces, forced), err = BR.transcribe_clip(be, Path(r["path"])), None
        except Exception as e:                           # failure => empty hypothesis, kept
            txt, npieces, forced, err = "", 0, 0, f"{type(e).__name__}: {e}"
            failures += 1
        sync()
        dt = time.perf_counter() - t0
        times.append(dt)
        preds.append({"file": r["file"], "utt_id": r.get("utt_id"), "split": r["split"], "stratum": r.get("stratum"),
                      "speaker": r.get("speaker"), "reference": r["reference"], "raw_reference": r["raw_reference"],
                      "duration": r.get("duration"), "ok": err is None, "transcript": txt,
                      "wall_clock_seconds": round(dt, 6), "error": err, "n_pieces": npieces, "forced_cuts": forced,
                      "finish_reasons": list(be.finish_reasons), "pieces": list(be.pieces)})
        if (i + 1) % 500 == 0:
            print(f"  [{tag}] {i + 1}/{len(rows)} {np.mean(times) * 1000:.1f} ms/clip", flush=True)
    t = np.array(times)
    meta = {**meta_extra, "n": len(preds), "failures": failures,
            "cap_hit_pieces": sum(f == "length" for p in preds for f in p["finish_reasons"]),
            "pieces": sum(len(p["pieces"]) for p in preds),
            "ms_per_clip_mean": round(float(t.mean() * 1000), 2), "ms_per_clip_median": round(float(np.median(t) * 1000), 2),
            "ms_per_clip_p95": round(float(np.percentile(t, 95) * 1000), 2), "batch_size": 1,
            "start": t_start, "end": time.strftime("%F %T")}
    (d / "predictions.json").write_text(json.dumps(preds, ensure_ascii=False, indent=1))
    (d / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[{tag}] n={len(preds)} failures={failures} cap-hit pieces={meta['cap_hit_pieces']} "
          f"{meta['ms_per_clip_mean']} ms/clip", flush=True)
    return 0


def engine_versions(kind):
    out = {}
    try:
        if kind == "whisper_ct2":
            import ctranslate2, faster_whisper
            out.update(ctranslate2=ctranslate2.__version__, faster_whisper=faster_whisper.__version__)
        else:
            import torch, vllm
            out.update(vllm=vllm.__version__, torch=torch.__version__)
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["rumble", "voxtral", "whisper_vllm", "whisper_ct2"])
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--label", required=True)
    ap.add_argument("--part", action="append", default=[], help="KEY=manifest1,manifest2,...")
    ap.add_argument("--nospeech", default="", help="no-speech manifest (decoded through the same per-clip loop)")
    ap.add_argument("--beam", type=int, default=1); ap.add_argument("--ct2-gate", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke tests: first N rows per part")
    a = ap.parse_args()
    out = Path(a.out)
    if a.kind == "rumble":
        be = RumbleDeploy(a.model)
        rule = f"max_tokens = ceil({TPW} * ({SLACK} + {WPS} * piece_s))"
    elif a.kind == "voxtral":
        be = VoxtralDeploy(a.model)
        rule = f"max_tokens {PROTOCOL_CAP}"
    elif a.kind == "whisper_vllm":
        be = WhisperVLLM(a.model)
        rule = "max_tokens 444 (448 decoder positions - 4 prompt tokens)"
    else:
        be = CT2Whisper(a.model, beam=a.beam, gate=a.ct2_gate)
        rule = f"max_new_tokens 444, beam {a.beam}" + (", faster-whisper no-speech gate on" if a.ct2_gate else "")
    parts = [p.split("=", 1) for p in a.part]
    rc = 0
    for key, mans in parts:
        mans = mans.split(",")
        rows = dev_rows(mans)
        rows = rows[:a.limit] if a.limit else rows
        extra = {"label": a.label, "kind": a.kind, "model": a.model, "manifests": [Path(m).name for m in mans],
                 "manifests_sha256": [hashlib.sha256(Path(m).read_bytes()).hexdigest() for m in mans], "cap_rule": rule,
                 "decoding": "greedy" if a.kind != "whisper_ct2" or a.beam == 1 else f"beam {a.beam}",
                 **engine_versions(a.kind)}
        rc = max(rc, run_set(be, rows, out / f"dev_{key}", extra, f"{a.label} {key}", cuda_sync=a.kind != "whisper_ct2"))
    if a.nospeech:
        rows = nospeech_rows(a.nospeech)
        rows = rows[:a.limit] if a.limit else rows
        extra = {"label": a.label, "kind": a.kind, "model": a.model, "manifests": [Path(a.nospeech).name],
                 "cap_rule": rule, **engine_versions(a.kind)}
        rc = max(rc, run_set(be, rows, out / "dev_nospeech", extra, f"{a.label} nospeech", cuda_sync=a.kind != "whisper_ct2"))
    return rc


if __name__ == "__main__":
    sys.exit(main())
