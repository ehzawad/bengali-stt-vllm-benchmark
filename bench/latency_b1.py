"""Batch-1 latency harness: ONE engine per process, one model, clips one after another (the interactive workload).

    python latency_b1.py --arm KIND:MODEL_DIR[+beam:4] --out OUT.json [--data WORKLOAD_DIR] [--limit N]
      KIND = rumble | voxtral | whisper_vllm | whisper_ct2

Workload: WORKLOAD_DIR/manifest.json {"clips": [{id, bucket, seconds, path}], "warmup": [...]} with WORKLOAD_DIR/wav/
(16 kHz mono PCM16 WAV = the raw requests). The published 600-clip workload has 200 clips each of 3-6 s, 10-13 s and
20-25 s plus 24 warm-up clips (data/workloads/latency600.json); the 200-clip accuracy mix is data/workloads/mix200.json.
Copy the wav files to a local disk first (latency_matrix.sh does this and warms the page cache).
Audio path (every model): asr_core.load_audio -> asr_core.chunks (25 s) -> PCM16 staging round trip -> model.
Engines (vLLM 0.34 unless noted; prefix cache and multimodal processor cache OFF for every vLLM arm; seed 0;
gpu_memory_utilization $GPU_UTIL, default 0.85; max_num_seqs 8):
  rumble        LLM(max_model_len 4096), prompt and post-processing of bench_run.RumbleVLLMBackend, greedy,
                max_tokens = ceil(1.313 * (4 + 5.025 * piece_seconds)), skip_special_tokens False
  voxtral       LLM(tokenizer/config/load format mistral, max_model_len 2048), mistral_common
                encode_transcription(language="bn") built INSIDE the timed region (it is part of serving a clip), greedy,
                max_tokens 500
  whisper_vllm  LLM(max_model_len 448), decoder prompt <|startoftranscript|><|bn|><|transcribe|><|notimestamps|>,
                greedy, max_tokens 444
  whisper_ct2   faster-whisper WhisperModel(float16).transcribe per piece: language bn, temperature 0 only, no
                timestamps / VAD / previous-text conditioning / no-speech gating, beam from +beam:<k> (default 1),
                max_new_tokens 444
Timed region per clip: CUDA sync -> read raw request -> preprocess -> generate per piece -> join text -> CUDA sync.
24 warm-up clips first (never timed). Output: per-clip ms, tokens, finish reasons; mean / p50 / p95.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
TPW, SLACK, WPS = 1.313, 4.0, 5.025
PROMPT_W = "<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>"
SPECIAL = re.compile(r"<\|[a-z_]+\|>")


class MemPoll:
    """peak used MiB of the card (nvidia-smi every 0.5 s) while the engine runs"""
    def __init__(self):
        self.peak, self.stop = 0, False
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.stop:
            try:
                v = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                                text=True).split()[0])
                self.peak = max(self.peak, v)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=os.environ.get("SPEED_DATA", ""))
    ap.add_argument("--mode", default="b1", choices=["b1"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    parts = a.arm.split("+")
    kind, model = parts[0].split(":", 1)
    opts = dict(p.split(":", 1) for p in parts[1:] if ":" in p)
    beam = int(opts.get("beam", 1))
    man = json.loads(Path(a.data, "manifest.json").read_text())
    loc = lambda c: str(Path(a.data, "wav", Path(c["path"]).name))  # noqa: E731
    clips = man["clips"][:a.limit] if a.limit else man["clips"]
    warm = man["warmup"]
    import soundfile as sf
    import bench_run as BR
    import asr_core
    util = float(os.environ.get("GPU_UTIL", "0.85"))
    mp = MemPoll()
    t_load0 = time.time()
    eng = {}
    if kind in ("rumble", "voxtral", "whisper_vllm"):
        import torch
        import vllm
        from vllm import LLM, SamplingParams
        base = dict(model=model, gpu_memory_utilization=util, max_num_seqs=8, limit_mm_per_prompt={"audio": 1}, seed=0,
                    enable_prefix_caching=False, mm_processor_cache_gb=0, disable_log_stats=False)
        if kind == "rumble":
            kw = dict(base, max_model_len=4096)
        elif kind == "voxtral":
            kw = dict(base, tokenizer_mode="mistral", config_format="mistral", load_format="mistral", max_model_len=2048)
        else:
            kw = dict(base, max_model_len=448)
        llm = LLM(**kw)
        sync = torch.cuda.synchronize
        eng = {"vllm": vllm.__version__, "torch": torch.__version__, "engine_kwargs": {k: str(v) for k, v in kw.items()}}
        if kind == "rumble":
            P = BR.RumbleVLLMBackend.PROMPT

            def gen_one(w):
                sp = SamplingParams(temperature=0.0, max_tokens=math.ceil(TPW * (SLACK + WPS * len(w) / 16000)),
                                    skip_special_tokens=False)
                o = llm.generate([{"prompt": P, "multi_modal_data": {"audio": (w, 16000)}}], sp, use_tqdm=False)[0].outputs[0]
                return SPECIAL.sub("", o.text.split("<asr_text>")[-1]).strip(), len(o.token_ids), o.finish_reason
            cap_rule = f"max_tokens = ceil({TPW} * ({SLACK} + {WPS} * piece_s))"
        elif kind == "voxtral":
            from mistral_common.protocol.transcription.request import TranscriptionRequest
            from mistral_common.tokens.tokenizers.audio import Audio
            instruct = llm.get_tokenizer().instruct
            SP = SamplingParams(temperature=0.0, max_tokens=500)

            def gen_one(w):
                au = Audio(w, 16000, format="wav")
                tok = instruct.encode_transcription(TranscriptionRequest(model=model, audio=au.to_base64(au.format), language="bn"))
                req = {"prompt_token_ids": tok.tokens, "multi_modal_data": {"audio": [(x.audio_array, 16000) for x in tok.audios]}}
                o = llm.generate([req], SP, use_tqdm=False)[0].outputs[0]
                return o.text.strip(), len(o.token_ids), o.finish_reason
            cap_rule = "max_tokens 500"
        else:
            SP = SamplingParams(temperature=0.0, max_tokens=444)

            def gen_one(w):
                req = {"encoder_prompt": {"prompt": "", "multi_modal_data": {"audio": (w, 16000)}}, "decoder_prompt": PROMPT_W}
                o = llm.generate([req], SP, use_tqdm=False)[0].outputs[0]
                return o.text.strip(), len(o.token_ids), o.finish_reason
            cap_rule = "max_tokens 444"
        try:
            vc = llm.llm_engine.vllm_config
            eng["effective"] = {"enable_prefix_caching": vc.cache_config.enable_prefix_caching,
                                "mm_processor_cache_gb": vc.model_config.multimodal_config.mm_processor_cache_gb,
                                "async_scheduling": vc.scheduler_config.async_scheduling,
                                "max_num_batched_tokens": vc.scheduler_config.max_num_batched_tokens,
                                "quantization": str(vc.model_config.quantization)}
        except Exception as e:  # noqa: BLE001
            eng["effective"] = f"ERR {e}"
    elif kind == "whisper_ct2":
        import ctranslate2
        import faster_whisper
        from faster_whisper import WhisperModel
        fw = WhisperModel(model, device="cuda", compute_type="float16")
        sync = lambda: None  # noqa: E731  (CTranslate2 calls return after the GPU work)
        TKW = dict(language="bn", task="transcribe", beam_size=beam, temperature=0.0, condition_on_previous_text=False,
                   without_timestamps=True, vad_filter=False, max_new_tokens=444, no_speech_threshold=None,
                   log_prob_threshold=None, compression_ratio_threshold=None)
        eng = {"ctranslate2": ctranslate2.__version__, "faster_whisper": faster_whisper.__version__,
               "engine_kwargs": {"device": "cuda", "compute_type": "float16", **{k: str(v) for k, v in TKW.items()}}}

        def gen_one(w):
            segs = list(fw.transcribe(w, **TKW)[0])
            ntok = sum(len(s.tokens) for s in segs)
            return " ".join(s.text.strip() for s in segs if s.text.strip()), ntok, ("length" if ntok >= 444 else "stop")
        cap_rule = f"max_new_tokens 444, beam {beam}"
    else:
        raise SystemExit(f"unknown kind {kind}")
    t_load = time.time() - t_load0

    def pieces_of(path):                       # the harness audio path
        audio, _ = asr_core.load_audio(path)
        ps = asr_core.chunks(audio)[0]
        with tempfile.TemporaryDirectory(prefix="stt_bn_") as td:
            out = []
            for i, p in enumerate(ps):
                fp = str(Path(td) / f"chunk_{i:03d}.wav")
                sf.write(fp, np.clip(p, -1.0, 1.0), 16000, subtype="PCM_16")
                out.append(BR._read_staged(fp))
            return out

    def transcribe_b1(c):
        ws = pieces_of(loc(c))
        outs = [gen_one(w) for w in ws]
        return " ".join(t for t, _, _ in outs if t), sum(n for _, n, _ in outs), [f for _, _, f in outs], len(ws)

    res = {"arm": a.arm, "mode": "b1", "gpu": BR.gpu_state().split(",")[0], **eng, "engine_load_s": round(t_load, 1),
           "n_clips": len(clips), "cap_rule": cap_rule, "beam": beam, "warmup_pass": f"{len(warm)} clips"}
    print(json.dumps({k: res[k] for k in ("arm", "gpu", "engine_load_s")}), flush=True)
    for c in warm:
        transcribe_b1(c)
    sync()
    ms, rows = [], []
    for c in clips:
        sync(); t0 = time.perf_counter()
        text, ntok, fin, npieces = transcribe_b1(c)
        sync(); dt = (time.perf_counter() - t0) * 1000
        ms.append(dt)
        rows.append({"id": c["id"], "bucket": c["bucket"], "seconds": c["seconds"], "ms": round(dt, 3), "ntok": ntok,
                     "finish": fin, "pieces": npieces, "text": text})
    ms = np.array(ms)
    res["b1"] = {"rows": rows, "mean": float(ms.mean()), "p50": float(np.median(ms)), "p95": float(np.percentile(ms, 95)),
                 "total_s": float(ms.sum() / 1000), "audio_s": float(sum(c["seconds"] for c in clips))}
    mp.stop = True
    res["peak_mem_mib"] = mp.peak
    print(f"[{a.arm}|b1] {ms.mean():.2f} ms/clip (p50 {np.median(ms):.2f}, p95 {np.percentile(ms, 95):.2f}); "
          f"{np.mean([r['ntok'] for r in rows]):.2f} tok/clip; cap hits {sum(f == 'length' for r in rows for f in r['finish'])}",
          flush=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False))
    print("HARNESS_DONE", a.arm, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
