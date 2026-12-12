"""No-speech decodes for the vLLM chat / Voxtral models: every clip of the no-speech manifest (noise, room tone, near
silence, non-speech stretches of the audiobooks) in one batched LLM.generate call, greedy.

    python decode_nospeech.py --kind rumble|voxtral --model DIR --out OUT.jsonl [--manifest NOSPEECH.jsonl] [--limit N]

  rumble   prompt = the model card's prompt (system <nodigits><nofiller><verbatim>, assistant prefix
           "language Bengali<asr_text>"), per-clip cap ceil(1.313 * (4 + 5.025 * seconds)), special tokens stripped,
           text after <asr_text> kept; max_model_len 4096, gpu util 0.85, prefix / mm-processor caches off, seed 0.
  voxtral  request = mistral_common encode_transcription(language="bn"), max_tokens 500, max_model_len 2048.
Whisper (vLLM and faster-whisper) no-speech decodes use decode_accuracy.py --nospeech (the per-clip accuracy loop).
A clip counts as a hallucination when the hypothesis is non-empty after strip(). Output rows: {id, kind, hyp, finish, ntok}.
"""
import argparse
import json
import math
import re
from pathlib import Path

import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["rumble", "voxtral"]); ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--gpu-util", type=float, default=0.85)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8") if l.strip()]
    rows = rows[:a.limit] if a.limit else rows
    wavs = []
    for r in rows:
        x, sr = sf.read(r["audio_filepath"], dtype="float32")
        assert sr == 16000 and x.ndim == 1, r["id"]
        wavs.append(x)
    from vllm import LLM, SamplingParams
    if a.kind == "rumble":
        AUDIO = "<|audio_start|><|audio_pad|><|audio_end|>"
        P = ("<|im_start|>system\n<nodigits><nofiller><verbatim><|im_end|>\n<|im_start|>user\n" + AUDIO +
             "<|im_end|>\n<|im_start|>assistant\nlanguage Bengali<asr_text>")
        llm = LLM(model=a.model, max_model_len=4096, gpu_memory_utilization=a.gpu_util, limit_mm_per_prompt={"audio": 1},
                  seed=0, mm_processor_cache_gb=0, enable_prefix_caching=False)
        SPECIAL = re.compile(r"<\|[a-z_]+\|>")
        reqs = [{"prompt": P, "multi_modal_data": {"audio": (x, 16000)}} for x in wavs]
        sps = [SamplingParams(temperature=0.0, max_tokens=math.ceil(1.313 * (4 + 5.025 * r["duration"])),
                              skip_special_tokens=False) for r in rows]
        outs = llm.generate(reqs, sps, use_tqdm=False)
        texts = [SPECIAL.sub("", o.outputs[0].text.split("<asr_text>")[-1]).strip() for o in outs]
    else:
        from mistral_common.protocol.transcription.request import TranscriptionRequest
        from mistral_common.tokens.tokenizers.audio import Audio
        llm = LLM(model=a.model, tokenizer_mode="mistral", config_format="mistral", load_format="mistral",
                  gpu_memory_utilization=a.gpu_util, max_model_len=2048, max_num_seqs=8, limit_mm_per_prompt={"audio": 1},
                  seed=0)
        instruct = llm.get_tokenizer().instruct
        reqs = []
        for x in wavs:
            au = Audio(x, 16000, format="wav")
            tok = instruct.encode_transcription(TranscriptionRequest(model=a.model, audio=au.to_base64(au.format), language="bn"))
            reqs.append({"prompt_token_ids": tok.tokens, "multi_modal_data": {"audio": [(y.audio_array, 16000) for y in tok.audios]}})
        outs = llm.generate(reqs, SamplingParams(temperature=0.0, max_tokens=500), use_tqdm=False)
        texts = [o.outputs[0].text.strip() for o in outs]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r, o, t in zip(rows, outs, texts):
            f.write(json.dumps({"id": r["id"], "kind": r["kind"], "hyp": t, "finish": o.outputs[0].finish_reason,
                                "ntok": len(o.outputs[0].token_ids)}, ensure_ascii=False) + "\n")
    ne = sum(bool(t) for t in texts)
    print(f"{a.kind}: {ne} / {len(rows)} clips with a non-empty hypothesis")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
