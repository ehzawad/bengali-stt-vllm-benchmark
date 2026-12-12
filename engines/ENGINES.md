# Other inference engines

Is vLLM the right engine for all three models? We ran each model on the alternatives that support it, on the same
GPU, with vLLM 0.34 in the same job as the reference.

**Answer: vLLM is the best engine overall.** TensorRT-LLM ties it for Whisper on single clips, and it is a few percent
faster in-process at 8-128 requests at once. It is slower at 256, it has no HTTP transcription endpoint, and its
tie needs a setting that NVIDIA's own Whisper tests leave off. At their best settings the other engines take
1.5-1.85x as long as vLLM per single clip.

## Setup, the same for every arm

- Workload: the benchmark's 600-clip batch-1 workload, the same clips as `data/workloads/latency600.json` (200 each
  of 3-6 s, 10-13 s and 20-25 s), or its first 100 clips for screens. The audio path is the benchmark's: 25-s pieces, PCM16
  staging, timed from reading the request to the joined text, CUDA-synchronised.
- Decoding: greedy, with the benchmark's prompts and caps. Whisper uses `<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>`
  with 444 new tokens at most. Voxtral uses the transcription request for language `bn` with 500 tokens at most.
  Rumble uses the model-card prompt with a cap of `ceil(1.313 * (4 + 5.025 * seconds))` tokens per piece.
- Every engine run sits next to a vLLM run of the same model in the same job, and ratios are taken against that run.
  Two exceptions: Whisper on transformers is compared with the previous job's vLLM run on the same 100 clips, and
  faster-whisper with an earlier paired run.
- Engines run in-process, with no HTTP front end. `trtllm-serve` 1.3.0 has no audio transcription endpoint.

## Whisper (Tugstugi Whisper-medium)

Batch 1, ms per clip, against vLLM in the same job.

| engine | ms per clip | x vLLM | identical text |
|---|---|---|---|
| TensorRT-LLM 1.3.0, overlap scheduler on | 283.3 | 1.00 (0.998) | 527 / 600 |
| TensorRT-LLM 1.3.0, defaults | 355.3 | 1.22 | 527 / 600 |
| TensorRT-LLM 1.2.1, TensorRT engines | 329.0 | 1.15 | 515 / 600 |
| transformers, static cache + compile | 448.0 | 1.55 (100 clips) | 91 / 100 |
| transformers, eager | 1,477 | 5.1 (100 clips) | 92 / 100 |
| faster-whisper 1.2.1, greedy | 504.1 | 1.77 | earlier paired run |

- The vLLM references were 283.6-284.1 ms (overlap job), 288.7-290.7 (default job) and 285.8-286.4 (1.2.1 job). Two
  runs per arm, A-B-B-A order, 600 clips. faster-whisper: `results/rumble_vs_whisper/RESULTS.md` section 7.
- Accuracy on SVQ (5,300 clips), TensorRT-LLM vs vLLM 18.25 WER:
  - 1.3.0: 18.27, a difference of +0.02 [-0.03, +0.06]. 5,192 identical transcripts. Overlap on and off give the
    same transcripts (SVQ, and 600 / 600 on the batch-1 workload).
  - 1.2.1 fp16: 18.28, +0.03 [-0.02, +0.08]. 5,167 identical.
- transformers: the harness counts every clip as a cap hit because the rows that `generate` returns carry no end
  token. The mean of 90.8 tokens per clip (vLLM 90.4, cap 444) shows that the decodes ended normally.

Many requests at once, in-process closed loop (N requests at once over the 600 clips' pieces). vLLM is
`AsyncLLM` with `max_num_batched_tokens=8192`. Same job, A-B-B-A, 2 runs each, audio seconds per second:

| N | vLLM 0.34 | TensorRT-LLM 1.3.0 | difference |
|---|---|---|---|
| 8 | 159.3 | 178.0 | +11.7 % |
| 32 | 248.7 | 264.1 | +6.2 % |
| 64 | 271.5 | 285.6 | +5.2 % |
| 128 | 291.0 | 299.3 | +2.8 % |
| 256 | 305.5 | 299.6 | -1.9 % |

- TensorRT-LLM 1.3.0 runs with the overlap scheduler, max batch 128 and encoder batch 16. With its defaults it peaked
  at 278.5 at N=256. TensorRT-LLM 1.2.1's C++ executor peaked at 285.7, against vLLM 304.1 in that job.
- These in-process numbers do not compare with the served benchmark (`results/serving/`): there, a client sends
  audio over HTTP and the window rules differ.
- Offline batched (one `generate` call over 256 pieces at a time): vLLM 283.9, TensorRT-LLM 1.3.0 with overlap
  274.9 audio-s/s (same job).

## Slim Voxtral and Rumble

Batch 1, first 100 clips, against vLLM in the same job.

| model and engine | ms per clip | x vLLM | identical text |
|---|---|---|---|
| Slim Voxtral, transformers static + compile | 330.1 | 1.85 | 91 / 100 |
| Slim Voxtral, transformers eager | 383.9 | 2.13 | 89 / 100 |
| Rumble, SGLang 0.5.23 | 124.5 | 1.54 | 87 / 100 |
| Rumble, transformers static + compile | 143.3 | 1.80 | 93 / 100 |
| Rumble, transformers eager | 534.5 | 6.6 | 91 / 100 |

- vLLM references: Slim Voxtral 178.8 / 180.4 ms, Rumble 79.8 / 80.8 ms.
- SGLang 0.5.23 has no Voxtral transcription mode, so Slim Voxtral was not run on it.
- Whisper was not run on SGLang either.

## Versions

| engine | version | torch | transformers |
|---|---|---|---|
| vLLM (reference; transformers arms ran here too) | 0.34.0 | 2.14.0+cu130 | 5.22.2 |
| TensorRT-LLM | 1.3.0 | 2.14.0+cu132 | 5.5.4 |
| TensorRT-LLM (TensorRT 10.14.1) | 1.2.1 | 2.9.1+cu130 | 4.57.3 |
| SGLang (flashinfer 0.7.2) | 0.5.23 | 2.14.1 | 5.19.0 |

All on Python 3.12, a single NVIDIA GPU (exact configuration not disclosed because of infrastructure constraints).

## Recipes

### TensorRT-LLM 1.3.0 (PyTorch backend, LLM API)

```bash
uv venv -p 3.12 trtllm130
uv pip install --python trtllm130/bin/python \
  --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu132 \
  --index-strategy unsafe-best-match "tensorrt_llm==1.3.0" openmpi soundfile librosa jiwer
```

The engine takes the Hugging Face Whisper folder directly:

```python
from tensorrt_llm.llmapi import LLM, CudaGraphConfig, EncodeCudaGraphConfig, KvCacheConfig, SamplingParams, SchedulerConfig
mbs, ebs = 8, 8          # batch 1 runs; the many-requests runs used mbs=128, ebs=16, free_gpu_memory_fraction=0.85, cross_kv_cache_fraction=0.7
gs = [b for b in (1, 2, 4, 8, 16, 32, 64, 128, 256) if b <= mbs]
llm = LLM(whisper_dir, attn_backend="TRTLLM", dtype="bfloat16", model_kwargs={"torch_dtype": "bfloat16"},
          cuda_graph_config=CudaGraphConfig(batch_sizes=gs, enable_padding=True),
          encoder_cuda_graph_config=EncodeCudaGraphConfig(batch_sizes=[b for b in gs if b <= ebs], enable_padding=True),
          disable_overlap_scheduler=False,          # the overlap scheduler: 283 ms/clip on, 355 off
          scheduler_config=SchedulerConfig(use_python_scheduler=True),
          enable_chunked_prefill=False, max_batch_size=mbs, max_beam_width=1, max_input_len=1500,
          max_num_tokens=max(8192, 1500 * ebs), encoder_max_batch_size=ebs,
          kv_cache_config=KvCacheConfig(enable_block_reuse=False, free_gpu_memory_fraction=0.80, cross_kv_cache_fraction=0.5))
llm._add_whisper_suppress_tokens_logits_processor = lambda sp: None   # vLLM parity, see below
req = {"prompt": "<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>", "multi_modal_data": {"audio": [(wave_16k, 16000)]}}
out = llm.generate([req], SamplingParams(temperature=0.0, max_tokens=444))
```

- The overlap scheduler is what makes the tie. NVIDIA's Whisper tests for this backend run with it disabled and with
  the Python scheduler.
- The C++ capacity scheduler gave the same speed (350.5 vs 353.6 ms without overlap, 285.1 vs 285.7 with it). Running
  the executor in an MPI worker process was 4 % slower.
- TensorRT-LLM adds the checkpoint's `begin_suppress_tokens` logits processor by default, and vLLM does not. The line
  above switches it off for parity. With it on: same speed (353.5 ms) and the same transcripts (600 / 600).

### TensorRT-LLM 1.2.1 (TensorRT engines, C++ executor)

1.2.1 is the last release with the `trtllm-build` engine backend that NVIDIA's `examples/models/core/whisper` uses.

```bash
uv venv -p 3.12 trtllm121
uv pip install --python trtllm121/bin/python \
  --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu130 \
  --index-strategy unsafe-best-match "tensorrt_llm==1.2.1" openmpi soundfile librosa jiwer openai-whisper tiktoken
uv pip install --python trtllm121/bin/python "pyarrow==19.0.1"   # pyarrow 26 needs NumPy 2; 1.2.1 keeps NumPy 1.26
U=https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/v1.2.1/examples/models/core/whisper
for f in convert_checkpoint.py run.py tokenizer.py whisper_utils.py distil_whisper/convert_from_distil_whisper.py; do
  mkdir -p "$(dirname $f)"; curl -sfo $f $U/$f; done
mkdir -p assets; for f in multilingual.tiktoken mel_filters.npz gpt2.tiktoken; do
  curl -sfLo assets/$f https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/$f; done
P=trtllm121/bin/python
$P distil_whisper/convert_from_distil_whisper.py --model_name $WHISPER_HF_DIR --output_dir assets --output_name medium
$P convert_checkpoint.py --model_dir assets --model_name medium --dtype float16 --logits_dtype float16 --output_dir ckpt_fp16
```

**Encoder position-table fix (needed).** `convert_checkpoint.py` recomputes the encoder's sinusoidal position table
instead of copying it. This checkpoint's own table differs by up to 0.0196, so put it back before building:

```python
import torch
from safetensors.torch import load_file, save_file
pe = torch.load("assets/medium.pt", map_location="cpu")["model_state_dict"]["encoder.positional_embedding"].float()
p = "ckpt_fp16/encoder/rank0.safetensors"; ck = load_file(p)
key = "transformer.position_embedding.weight"
if (pe - ck[key].float()).abs().max() > 1e-3:
    ck[key] = pe.to(ck[key].dtype).contiguous(); save_file(ck, p, metadata={"format": "pt"})
```

```bash
trtllm-build --checkpoint_dir ckpt_fp16/encoder --output_dir eng_fp16/encoder --moe_plugin disable --max_batch_size 16 \
  --gemm_plugin disable --bert_attention_plugin float16 --max_input_len 3000 --max_seq_len 3000 --max_num_tokens 48000
trtllm-build --checkpoint_dir ckpt_fp16/decoder --output_dir eng_fp16/decoder --moe_plugin disable --max_beam_width 1 \
  --max_batch_size 256 --max_seq_len 448 --max_input_len 14 --max_encoder_input_len 3000 --gemm_plugin float16 \
  --bert_attention_plugin float16 --gpt_attention_plugin float16 --kv_cache_type paged --remove_input_padding enable
```

- Build the engines on the GPU they are for (its own compute capability).
- Run: `tensorrt_llm.runtime.ModelRunnerCpp.from_dir(engine_dir=..., is_enc_dec=True, max_batch_size=..., max_input_len=3000, max_output_len=448, max_beam_width=1)`.
  Each request gets the same 4-token prompt, `encoder_output_lengths=1500`, `end_id=pad_id=50257`, and a log-mel
  computed on the GPU, the same as Hugging Face's `WhisperFeatureExtractor` on audio zero-padded to 30 s.
- The many-requests runs enqueue `tensorrt_llm.bindings.executor.Request`s on `runner.session` directly.
- The executor's CUDA-graph mode (`cuda_graph_mode=True`) was not stable: 401.9 and 310.2 ms in two runs. It is not
  used above.

### transformers (in the vLLM 0.34 environment)

- All arms load with `attn_implementation="sdpa"` in bfloat16, decode greedy, and run one clip at a time.
- "Static + compile": `generation_config.cache_implementation = "static"` and
  `generation_config.compile_config = CompileConfig(fullgraph=True, mode="reduce-overhead")`.
- Whisper: `WhisperForConditionalGeneration` with
  `generate(language="bn", task="transcribe", num_beams=1, do_sample=False, max_new_tokens=444, return_timestamps=False)`.
  - The checkpoint ships a generation config from before multilingual support, so set `is_multilingual`,
    `lang_to_id={"<|bn|>": ...}`, `task_to_id` and `no_timestamps_token_id` from its own tokenizer first.
  - `begin_suppress_tokens = None` matches vLLM.
- Slim Voxtral: `VoxtralForConditionalGeneration`, inputs from `processor.apply_transcription_request(language="bn", audio=wav_path, model_id=...)`,
  `max_new_tokens=500`.
- Rumble: `Qwen3ASRForConditionalGeneration` with the model-card prompt and the per-piece cap above.

### SGLang 0.5.23 (Rumble only)

SGLang loads Qwen3-ASR checkpoints in the upstream layout, so re-lay Rumble's transformers-native checkpoint first.
Tensors are unchanged:

```bash
python engines/sglang_relayout.py $MODEL_DIR/Rumble-2-Flash-bn rumble_sglang
```

```python
import sglang as sgl
e = sgl.Engine(model_path="rumble_sglang", mem_fraction_static=0.80, context_length=4096, max_running_requests=8,
               random_seed=0, log_level="warning")
o = e.generate(prompt=RUMBLE_PROMPT, audio_data="piece.wav",
               sampling_params={"temperature": 0.0, "max_new_tokens": cap, "skip_special_tokens": False})
text = o["text"].split("<asr_text>")[-1]
```

`RUMBLE_PROMPT` is the model-card prompt used everywhere in this repository (`bench/bench_run.py`, `RumbleBackend.PROMPT`).
