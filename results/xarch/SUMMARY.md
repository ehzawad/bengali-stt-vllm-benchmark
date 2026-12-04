> **Status, concurrency:** SUPERSEDED: these first A6000 server runs used vLLM 0.34's default max_num_batched_tokens (2048 on a 48 GB card, which limits Whisper to one encoded clip per engine step) and let the transcription endpoint retry torchcodec/FFmpeg on every Whisper and Voxtral request. Kept for the record; the published serving numbers are the like-for-like re-run in results/serving/like_for_like.json (--max-num-batched-tokens 8192 and the soundfile-decode plugin for every model).

> **Status, longform:** SUPERSEDED for the server-path wall times (same reasons; published: results/serving/like_for_like.json). The accuracy-decode long-form WER rows (A6000_existing|*) are not affected.

## RTX A6000

### Batch-1 latency: speed-harness workload, 600 clips (200 each of 3-6 s, 10-13 s, 20-25 s)

| model | ms/clip | p50 / p95 | x Rumble bf16 [95 %] |
|---|---|---|---|
| Rumble bf16 | 81.2 | 70 / 171 | 1 |
| Rumble FP8 | 83.5 | 72 / 174 | 1.03 [0.97, 1.09] |
| VS bf16 | 182.6 | 156 / 400 | 2.25 [2.16, 2.34] |
| VS NVFP4 | 104.7 | 94 / 193 | 1.29 [1.23, 1.34] |
| Rumble bf16 (second job) | 81.7 | 70 / 172 | 1 |
| Whisper vLLM | 285.7 | 262 / 550 | 3.50 [3.38, 3.62] |
| Whisper CT2 b4 | 645.0 | 581 / 1,311 | 7.90 [7.80, 7.99] |

| model | 3-6 s | 10-13 s | 20-25 s |
|---|---|---|---|
| Rumble bf16 | 42.8 | 70.0 | 130.9 |
| Rumble FP8 | 45.2 | 72.6 | 132.9 |
| VS bf16 | 94.7 | 157.7 | 295.5 |
| VS NVFP4 | 65.7 | 94.3 | 154.0 |
| Rumble bf16 (second job) | 43.0 | 70.6 | 131.4 |
| Whisper vLLM | 145.6 | 279.3 | 432.3 |
| Whisper CT2 b4 | 305.8 | 629.4 | 999.7 |

Two ABBA jobs (Rumble bf16 in both); each ratio is against the Rumble bf16 runs of its own job.
Runs per arm: R16 4, R8 4, VS16 4, VS4 4, R16_b 4, TW 4, TC4 4.
Ratio intervals: 95 % t-interval over the (job, block) pairs of the arm and Rumble bf16.

### Batch-1 latency: accuracy mix, 200 mixed_panel clips (mean 7.5 s)

| model | ms/clip | p50 / p95 | x Rumble bf16 [95 %] |
|---|---|---|---|
| Rumble bf16 | 53.4 | 45 / 112 | 1 |
| Rumble FP8 | 55.0 | 46 / 116 | 1.03 [0.79, 1.27] |
| VS bf16 | 115.9 | 95 / 254 | 2.17 [1.87, 2.47] |
| VS NVFP4 | 75.1 | 66 / 136 | 1.41 [1.23, 1.58] |
| Rumble bf16 (second job) | 53.5 | 45 / 114 | 1 |
| Whisper vLLM | 185.1 | 156 / 386 | 3.47 [1.51, 5.42] |
| Whisper CT2 b4 | 421.4 | 326 / 914 | 7.90 [-2.88, 18.69] |

| model | WER, view D | tokens/clip | cap hits/run |
|---|---|---|---|
| Rumble bf16 | 23.58 | 17.5 | 0.0 |
| Rumble FP8 | 23.06 | 17.3 | 0.0 |
| VS bf16 | 23.58 | 17.4 | 0.0 |
| VS NVFP4 | 23.18 | 17.2 | 0.0 |
| Rumble bf16 (second job) | 23.58 | 17.5 | 0.0 |
| Whisper vLLM | 29.98 | 50.7 | 0.0 |
| Whisper CT2 b4 | 29.59 | 49.4 | 0.0 |

Two ABBA jobs (Rumble bf16 in both); each ratio is against the Rumble bf16 runs of its own job.
Runs per arm: R16 2, R8 2, VS16 2, VS4 2, R16_b 2, TW 2, TC4 2.
Ratio intervals: 95 % t-interval over the (job, block) pairs of the arm and Rumble bf16.

### Concurrency: throughput, audio seconds per second (vLLM OpenAI server, closed loop, real clips)

| model | N=1 | N=4 | N=16 |
|---|---|---|---|
| Rumble bf16 | 164.9 | 409.8 | 835.6 |
| Rumble FP8 | 165.8 | 402.3 | 841.3 |
| VS bf16 | 62.4 | 157.1 | 255.1 |
| VS NVFP4 | 98.8 | 204.6 | 279.9 |
| Whisper vLLM | 34.8 | 110.6 | 197.6 |

| model | N=64 | N=256 |
|---|---|---|
| Rumble bf16 | 1,333.8 | 1,569.0 |
| Rumble FP8 | 1,325.8 | 1,572.9 |
| VS bf16 | 305.2 | 311.5 |
| VS NVFP4 | 329.8 | 324.2 |
| Whisper vLLM | 268.1 | 279.5 |

### Concurrency: per-request latency p50 / p95, ms

| model | N=1 | N=4 | N=16 |
|---|---|---|---|
| Rumble bf16 | 64 / 160 | 99 / 274 | 187 / 526 |
| Rumble FP8 | 64 / 161 | 101 / 280 | 185 / 515 |
| VS bf16 | 168 / 397 | 272 / 692 | 597 / 1,741 |
| VS NVFP4 | 116 / 213 | 211 / 461 | 624 / 1,292 |
| Whisper vLLM | 315 / 616 | 419 / 932 | 896 / 2,187 |

| model | N=64 | N=256 |
|---|---|---|
| Rumble bf16 | 530 / 1,213 | 1,818 / 3,474 |
| Rumble FP8 | 538 / 1,235 | 1,749 / 3,562 |
| VS bf16 | 1,923 / 5,905 | 9,164 / 15,197 |
| VS NVFP4 | 2,068 / 5,715 | 8,810 / 14,839 |
| Whisper vLLM | 2,489 / 6,408 | 10,717 / 16,264 |

### Concurrency: peak (RTF = wall seconds per audio second)

| model | peak audio s/s | at N | RTF |
|---|---|---|---|
| Rumble bf16 | 1,569.0 | 256 | 0.0006 |
| Rumble FP8 | 1,572.9 | 256 | 0.0006 |
| VS bf16 | 311.5 | 256 | 0.0032 |
| VS NVFP4 | 329.8 | 64 | 0.0030 |
| Whisper vLLM | 279.5 | 256 | 0.0036 |

### GPU memory per level (MiB used on the device, max over sessions)

| model | N=1 | N=4 | N=16 |
|---|---|---|---|
| Rumble bf16 | 41,803 | 43,131 | 47,057 |
| Rumble FP8 | 41,796 | 43,006 | 45,918 |
| VS bf16 | 41,993 | 42,107 | 42,497 |
| VS NVFP4 | 41,995 | 42,109 | 42,325 |
| Whisper vLLM | 42,058 | 42,058 | 42,058 |

| model | N=64 | N=256 |
|---|---|---|
| Rumble bf16 | 47,763 | 47,763 |
| Rumble FP8 | 48,498 | 48,498 |
| VS bf16 | 42,497 | 42,497 |
| VS NVFP4 | 42,329 | 42,329 |
| Whisper vLLM | 42,060 | 42,060 |

### Peak throughput vs a Rumble bf16 session on the same host (anchor)

| model | peak audio s/s | Rumble bf16 same host | ratio |
|---|---|---|---|
| Rumble FP8 | 1,572.9 | 1,593.2 | 0.99 |
| VS bf16 | 311.5 | 1,555.8 | 0.20 |
| VS NVFP4 | 329.8 | 1,571.4 | 0.21 |
| Whisper vLLM | 279.5 | 1,597.1 | 0.18 |

### Weights and KV cache (vLLM log)

| model | weights GiB | KV cache limit GiB | KV tokens |
|---|---|---|---|
| Rumble bf16 | 0.81 | 38.3 | 712,192 |
| Rumble FP8 | 0.61 | 38.5 | 716,800 |
| VS bf16 | 3.43 | 36.4 | 948,224 |
| VS NVFP4 | 2.00 | 37.8 | 985,088 |
| Whisper vLLM | 1.42 | 38.6 | 75,264 |

vLLM 0.34 grows its KV cache on demand up to the limit (extensible KV cache), so the device memory per level above tracks load; its periodic KV-usage log line is not written with 2 API servers.
Sessions per model: R16 2, R8 1, VS16 1, VS4 1, TW 1; request errors: R16 0, R8 0, VS16 0, VS4 0, TW 0; cap hits in windows: R16 24, R8 16, VS16 2, VS4 5, TW 0.

### Long audio: 4 audiobook recordings, 3.87 h (identical VAD pieces <= 25 s for every model)

| model | wall s [session 2] | RTF | WER / CER |
|---|---|---|---|
| Rumble bf16 | 15 [15] | 0.0011 | 20.01 / 5.07 |
| Rumble FP8 | 15 | 0.0011 | 20.11 / 5.09 |
| VS bf16 | 36 | 0.0026 | 18.63 / 4.73 |
| VS NVFP4 | 35 | 0.0025 | 18.70 / 4.74 |
| Whisper vLLM | 51 | 0.0036 | 20.39 / 5.15 |
| Whisper CT2 b4 | 701 | 0.0504 | 20.27 / 5.12 |

### One long file: the longest recording (m_pather, 65.1 min), end to end

| model | wall s | RTF | WER / cap hits / loops |
|---|---|---|---|
| Rumble bf16 | 4.1 | 0.0011 | 26.29 / 0 / 0 |
| Rumble FP8 | 4.0 | 0.0010 | 26.53 / 0 / 0 |
| VS bf16 | 9.8 | 0.0025 | 25.09 / 0 / 0 |
| VS NVFP4 | 9.6 | 0.0025 | 25.10 / 0 / 0 |
| Whisper vLLM | 14.3 | 0.0037 | 26.50 / 0 / 0 |
| Whisper CT2 b4 | 217.4 | 0.0557 | 26.21 / 0 / 0 |

vLLM models: one server, 64 pieces in flight, streamed requests; Whisper CT2 b4: faster-whisper in-process, pieces one after another (no server), its VAD on the CPU, cap hits = token count >= 444 (estimate). Totals over the 4 recordings: cap hits R16 0, R8 0, VS16 0, VS4 0, TW 0, TC4 0; loop runs >= 4: R16 0, R8 0, VS16 0, VS4 0, TW 0, TC4 0.

### Effective settings (batch-1 runs)

| arm | engine | gpu util / max len | token cap |
|---|---|---|---|
| Rumble bf16 | vLLM 0.34.0 | 0.85 / 4096 | max_tokens = ceil(1.313 * (4.0 + 5.025 * piece_s)) |
| Rumble FP8 | vLLM 0.34.0 | 0.85 / 4096 | max_tokens = ceil(1.313 * (4.0 + 5.025 * piece_s)) |
| VS bf16 | vLLM 0.34.0 | 0.85 / 2048 | max_tokens 500 |
| VS NVFP4 | vLLM 0.34.0 | 0.85 / 2048 | max_tokens 500 |
| Whisper vLLM | vLLM 0.34.0 | 0.85 / 448 | max_new_tokens 444 |
| Whisper CT2 b4 | CT2 4.9.1 beam 4 | - / - | max_new_tokens 444 |

### Server sessions: engine, quantisation kernels, device

| model | vLLM | kernel lines | device |
|---|---|---|---|
| Rumble bf16 | 0.34.0 | - | NVIDIA RTX A6000 |
| Rumble FP8 | 0.34.0 | quantization=compressed-tensors | NVIDIA RTX A6000 |
| VS bf16 | 0.34.0 | - | NVIDIA RTX A6000 |
| VS NVFP4 | 0.34.0 | Using MarlinNvFp4LinearKernel for NVFP4 GEMM; quantization=compressed-tensors | NVIDIA RTX A6000 |
| Whisper vLLM | 0.34.0 | - | NVIDIA RTX A6000 |

## Accuracy, RTX A6000 (existing full-set decodes; view D, frozen scorer)

| model | SVQ pooled (n=5,300) WER / CER | code-mixed SPRING-INX (n=1,301) WER / CER |
|---|---|---|
| Rumble bf16 | 16.97 / 5.07 | 26.85 / 10.49 |
| Rumble FP8 | 16.96 / 5.06 | 26.80 / 10.48 |
| VS bf16 | 16.44 / 4.98 | 26.16 / 10.01 |
| VS NVFP4 | 16.37 / 4.97 | 26.10 / 10.03 |
| Whisper vLLM | 18.25 / 5.53 | 33.30 / 14.97 |
| Whisper CT2 b4 | 18.26 / 5.52 | 32.93 / 14.79 |

| model | code-mixed lectures (n=2,618) WER / CER | mixed panel (n=1,917) WER / CER |
|---|---|---|
| Rumble bf16 | 23.18 / 11.44 | 22.60 / 9.66 |
| Rumble FP8 | 23.31 / 11.54 | 22.54 / 9.64 |
| VS bf16 | 21.41 / 9.48 | 22.81 / 9.73 |
| VS NVFP4 | 21.47 / 9.48 | 22.63 / 9.68 |
| Whisper vLLM | 26.94 / 10.92 | 28.60 / 13.55 |

SVQ pooled: WER minus Rumble bf16
| model | dWER [95 %] | dCER |
|---|---|---|
| Rumble FP8 | -0.01 [-0.11, +0.09] | -0.01 |
| VS bf16 | -0.53 [-0.82, -0.24] | -0.10 |
| VS NVFP4 | -0.60 [-0.91, -0.28] | -0.11 |
| Whisper vLLM | +1.28 [+0.81, +1.79] | +0.45 |
| Whisper CT2 b4 | +1.29 [+0.81, +1.79] | +0.44 |

code-mixed SPRING-INX: WER minus Rumble bf16
| model | dWER [95 %] | dCER |
|---|---|---|
| Rumble FP8 | -0.05 [-0.18, +0.06] | -0.01 |
| VS bf16 | -0.69 [-1.12, -0.21] | -0.48 |
| VS NVFP4 | -0.75 [-1.16, -0.33] | -0.46 |
| Whisper vLLM | +6.45 [+5.27, +7.61] | +4.48 |
| Whisper CT2 b4 | +6.08 [+4.98, +7.21] | +4.30 |

code-mixed lectures: WER minus Rumble bf16
| model | dWER [95 %] | dCER |
|---|---|---|
| Rumble FP8 | +0.12 [-0.03, +0.28] | +0.10 |
| VS bf16 | -1.78 [-3.03, -0.49] | -1.96 |
| VS NVFP4 | -1.72 [-2.90, -0.52] | -1.96 |
| Whisper vLLM | +3.75 [+1.79, +5.75] | -0.52 |

mixed panel: WER minus Rumble bf16
| model | dWER [95 %] | dCER |
|---|---|---|
| Rumble FP8 | -0.06 [-0.27, +0.15] | -0.03 |
| VS bf16 | +0.21 [-0.33, +0.76] | +0.06 |
| VS NVFP4 | +0.03 [-0.53, +0.60] | +0.01 |
| Whisper vLLM | +6.00 [+4.99, +6.96] | +3.89 |

| model | no-speech non-empty | of | decode failures |
|---|---|---|---|
| Rumble bf16 | 0 (0.0 %) | 1099 | 0 |
| Rumble FP8 | 0 (0.0 %) | 1099 | 0 |
| VS bf16 | 0 (0.0 %) | 1099 | 0 |
| VS NVFP4 | 0 (0.0 %) | 1099 | 0 |
| Whisper vLLM | 1099 (100.0 %) | 1099 | 0 |
| Whisper CT2 b4 | 1099 (100.0 %) | 1099 | 0 |

| model | long-form WER (existing A6000 decode) | CER | cap hits |
|---|---|---|---|
| Rumble bf16 | 20.01 | 5.09 | 0 |
| Rumble FP8 | 20.11 | 5.09 | 0 |
| VS bf16 | 18.62 | 4.74 | 0 |
| VS NVFP4 | 18.67 | 4.72 | 0 |
| Whisper vLLM | 20.38 | 5.14 | 0 |
| Whisper CT2 b4 | 20.27 | 5.12 | 0 |

## Drift check, RTX A6000: fixed 300-clip subset vs the existing A6000 decodes

| model | WER here / A6000 | identical text % | WER vs A6000 text |
|---|---|---|---|
| Rumble bf16 | 20.40 / 20.40 | 100.0 | 0.00 |
| Rumble FP8 | 20.09 / 20.09 | 100.0 | 0.00 |
| VS bf16 | 20.55 / 20.58 | 98.7 | 0.16 |
| VS NVFP4 | 20.22 / 20.19 | 97.7 | 0.39 |
| Whisper vLLM | 25.97 / 25.97 | 100.0 | 0.00 |
| Whisper CT2 b4 (200 clips) | 27.44 / 27.44 | 100.0 | 0.00 |

WER on the clips that have an existing A6000 decode (Whisper CT2 b4 has none for the mixed_panel part). Identical = same raw transcript string; WER vs A6000 text = this GPU's view-D text scored against the A6000 view-D text.

| model | file on disk, GB |  |  |
|---|---|---|---|
| Rumble bf16 | 0.85 |  |  |
| Rumble FP8 | 0.63 |  |  |
| VS bf16 | 3.66 |  |  |
| VS NVFP4 | 2.12 |  |  |
| Whisper vLLM | 3.06 |  |  |
| Whisper CT2 b4 | 1.53 |  |  |
