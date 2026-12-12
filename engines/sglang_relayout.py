#!/usr/bin/env python
"""Re-lay Rumble-2-Flash-bn (a transformers-native Qwen3-ASR checkpoint: model.audio_tower.*,
model.multi_modal_projector.*, model.language_model.*, config with top-level audio_config / text_config) into the
original Qwen3-ASR layout that SGLang 0.5.23's qwen3_asr loader expects (thinker.audio_tower.* incl. proj1 / proj2,
thinker.model.*, config.thinker_config). Tensors are copied unchanged and checked bit-equal after saving.
The feature extractor is WhisperFeatureExtractor with the base model's preprocessor parameters (BASE_PP below, or a
preprocessor_config.json given as the third argument). CPU only, a few seconds.
    python sglang_relayout.py RUMBLE_DIR OUT_DIR [BASE_PREPROCESSOR_JSON]"""
import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

BASE_PP = {"chunk_length": 30, "dither": 0.0, "feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 128,
           "hop_length": 160, "min_length": 8000, "n_fft": 400, "n_samples": 480000, "nb_max_frames": 3000,
           "padding_side": "right", "padding_value": 0.0, "return_attention_mask": True, "sampling_rate": 16000}

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=False)
c = json.load(open(os.path.join(src, "config.json")))
ac = dict(c["audio_config"]); ac["model_type"] = "qwen3_omni_moe_audio_encoder"; ac["max_source_positions"] = 1500
ac.pop("max_position_embeddings", None)
tc = dict(c["text_config"])
new = {"architectures": ["Qwen3ASRForConditionalGeneration"], "model_type": "qwen3_asr",
       "thinker_config": {"model_type": "qwen3_asr_thinker", "audio_config": ac, "text_config": tc,
                          "audio_token_id": c["audio_token_id"], "audio_start_token_id": c["audio_start_token_id"],
                          "audio_end_token_id": c["audio_end_token_id"]},
       "eos_token_id": c["eos_token_id"], "pad_token_id": c["pad_token_id"], "tie_word_embeddings": True,
       "dtype": "bfloat16", "support_languages": c.get("support_languages")}
json.dump(new, open(os.path.join(dst, "config.json"), "w"), indent=1)

sd = load_file(os.path.join(src, "model.safetensors"))
out = {}
for k, v in sd.items():
    if k.startswith("model.audio_tower."):
        nk = "thinker.audio_tower." + k[len("model.audio_tower."):]
    elif k.startswith("model.multi_modal_projector.linear_1."):
        nk = "thinker.audio_tower.proj1." + k.split(".")[-1]
    elif k.startswith("model.multi_modal_projector.linear_2."):
        nk = "thinker.audio_tower.proj2." + k.split(".")[-1]
    elif k.startswith("model.language_model."):
        nk = "thinker.model." + k[len("model.language_model."):]
    else:
        raise SystemExit(f"unmapped key {k}")
    out[nk] = v.contiguous()
assert len(out) == len(sd)
save_file(out, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
chk = load_file(os.path.join(dst, "model.safetensors"))
assert all(torch.equal(chk[nk], out[nk]) for nk in out)

pp = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else dict(BASE_PP)
pp["feature_extractor_type"] = "WhisperFeatureExtractor"
pp.pop("n_window", None)
json.dump(pp, open(os.path.join(dst, "preprocessor_config.json"), "w"), indent=1)
for f in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"]:
    if os.path.exists(os.path.join(src, f)):
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
print("converted", len(out), "tensors ->", dst)
