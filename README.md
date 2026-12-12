# Bengali speech-to-text on vLLM: a reproducible 3-model benchmark

Evidence repository for a published comparison of three Bengali speech-to-text models, all served with **vLLM 0.34**
on **a single NVIDIA GPU** (exact configuration not disclosed because of infrastructure constraints):

| code | model | Hugging Face | licence |
|---|---|---|---|
| R16 | Rumble-2-Flash-bn (bf16) | [ehzawad/Rumble-2-Flash-bn](https://huggingface.co/ehzawad/Rumble-2-Flash-bn) | research-only, non-commercial (gated) |
| VS16 | Voxtral-Mini-Slim-bn (bf16) | [ehzawad/Voxtral-Mini-Slim-bn](https://huggingface.co/ehzawad/Voxtral-Mini-Slim-bn) | research-only, non-commercial (gated) |
| TW | Tugstugi Whisper-medium, vLLM greedy | [bengaliAI/tugstugi_bengaliai-asr_whisper-medium](https://huggingface.co/bengaliAI/tugstugi_bengaliai-asr_whisper-medium) | Apache 2.0 |
| TC4 | the same Whisper on faster-whisper, beam 4 (sensitivity check) | CTranslate2 float16 conversion of TW | Apache 2.0 |
| R8, VS4 | secondary arms: [Rumble-2-Flash-bn-FP8](https://huggingface.co/ehzawad/Rumble-2-Flash-bn-FP8), [Voxtral-Mini-Slim-bn-NVFP4](https://huggingface.co/ehzawad/Voxtral-Mini-Slim-bn-NVFP4) | | as above |

Every number below points to the file in `results/` that backs it. `tools/verify_published.sh` recomputes the accuracy,
batch-1 latency and audiobook WER numbers on a CPU from the shipped per-utterance and per-run files (see
[REPRODUCE.md](REPRODUCE.md), step 0); the serving numbers are session means in `results/serving/`. Re-running the GPU
side needs the models, the test sets ([published on Hugging Face](https://huggingface.co/datasets/ehzawad/bengali-stt-benchmark-testsets),
or rebuilt from their sources by `data/build/`) and one NVIDIA GPU. The share images and their generator are in
[figures/](figures/README.md).

## Claims, the file that backs each one, and how to re-run it

Accuracy: WER / CER %, view D (see "Fairness"), 95 % paired bootstrap intervals for the difference to Rumble.
Source: `results/xarch/XAB_SCORES.json` (`accuracy`, `nospeech`, `longform`), tables in
[results/xarch/SUMMARY.md](results/xarch/SUMMARY.md); recomputed by `bench/score_accuracy.py` / `bench/longform_score.py`.

| test set (n) | Rumble | Slim Voxtral | Whisper vLLM | Whisper CT2 b4 |
|---|---|---|---|---|
| Google SVQ, 5 units (5,300) | 16.97 / 5.07 | 16.44 / 4.98 | 18.25 / 5.53 | 18.26 / 5.52 |
| code-mixed SPRING-INX (1,301) | 26.85 / 10.49 | 26.16 / 10.01 | 33.30 / 14.97 | 32.93 / 14.79 |
| audiobooks, 4 recordings, 3.87 h | 20.01 / 5.09 | 18.62 / 4.74 | 20.38 / 5.14 | 20.27 / 5.12 |
| no-speech clips with output (1,099) | 0 | 0 | 1,099 | 1,099 |

| difference to Rumble, WER [95 %] | Slim Voxtral | Whisper vLLM | Whisper CT2 b4 |
|---|---|---|---|
| SVQ | -0.53 [-0.82, -0.24] | +1.28 [+0.81, +1.79] | +1.29 [+0.81, +1.79] |
| code-mixed SPRING-INX | -0.69 [-1.12, -0.21] | +6.45 [+5.27, +7.61] | +6.08 [+4.98, +7.21] |

- Audiobooks: 4 recordings give no three-model interval. A separate two-model decode in
  [results/rumble_vs_whisper/RESULTS.md](results/rumble_vs_whisper/RESULTS.md) has Rumble at 20.10 and Whisper vLLM
  +0.28 [-0.32, +0.75] (a tie). The reference is the printed book, so these WERs compare models; they are not absolute.
- Additional sets (not in the headline, in SUMMARY.md): MUCS 2021 blind lectures 23.18 / 21.41 / 26.94,
  mixed panel 22.60 / 22.81 / 28.60.
- Kaggle validation appendix (two models, `results/rumble_vs_whisper/TUG_SCORES.json`): Tugstugi's validation list
  (1,418) Rumble 9.49, Whisper vLLM 9.10 (-0.39 [-0.88, +0.10]), Kaggle-notebook fp32 recipe 8.96 (-0.52 [-0.99, -0.05]).

Speed on the same GPU. Batch-1 latency: `results/xarch/XAB_SCORES.json` `latency`, raw runs in `results/raw/latency/`,
recomputed by `bench/score_speed.py`.

| batch-1 latency, 600 clips (3-6 / 10-13 / 20-25 s) | ms per clip (p50 / p95) | x Rumble [95 %] |
|---|---|---|
| Rumble | 81.2 (70 / 171) | 1 |
| Slim Voxtral | 182.6 (156 / 400) | 2.25 [2.16, 2.34] |
| Whisper vLLM | 285.7 (262 / 550) | 3.50 [3.38, 3.62] |
| Whisper CT2 beam 4 | 645.0 (581 / 1,311) | 7.90 [7.80, 7.99] |

Two ABBA jobs on the same card (Rumble + Slim; Rumble + Whisper), each ratio against the Rumble runs of its own job
(Rumble 81.2 and 81.7 ms/clip). 4 runs of 600 clips per model.

Secondary arms: Rumble FP8 83.5 ms (1.03x [0.97, 1.09]), Slim NVFP4 104.7 ms (1.29x [1.23, 1.34]); accuracy within
0.1 WER of their bf16 models (SUMMARY.md).

Serving, like-for-like (the published images 3-5): one vLLM 0.34 OpenAI-compatible server per model with identical
flags, including `--max-num-batched-tokens 8192` and the soundfile-decode plugin, and the same CPU and RAM for every
model. Two sessions per model, A-B-B-A, closed loop; N = users at once. Source: [results/serving/like_for_like.json](results/serving/like_for_like.json).

| like-for-like | Rumble | Slim Voxtral | Whisper vLLM |
|---|---|---|---|
| audio s per s at N = 256 | 1,497.5 | 329.6 | 321.1 |
| latency at N = 256, p50 / p95 s | 1.9 / 3.7 | 6.2 / 20.2 | 7.4 / 19.2 |
| audiobooks 3.87 h, wall s (64 pieces at once) | 15.8 | 35.8 | 47.5 |

Whisper CT2 beam 4 has no server; it takes 701 s for the audiobooks in-process. At N = 1, 4, 16 and 64, Slim Voxtral
is ahead of Whisper as well. Long-form WER is unchanged by the server settings (Rumble 20.07-20.12, Slim 18.64-18.66,
Whisper 20.35-20.37 per session).

Each model at its best (image 6): the fastest setup found per model, same GPU, and the same CPU and RAM for every
arm. Source: [results/serving/best_per_model.json](results/serving/best_per_model.json).

| at its best | setup beyond the shared flags | audio s/s at N = 256 | 1 clip p50 / audiobooks |
|---|---|---|---|
| Rumble | bf16, 4 API servers | 1,922.2 | 66 ms / 14.8 s |
| Slim Voxtral | bf16 (no lever helped) | 331.2 | 146 ms / 38.0 s |
| Slim Voxtral NVFP4 | 4-bit build, same accuracy | 316.9 | 92 ms / 38.7 s |
| Whisper vLLM | batch budget 8192 only (no other lever helped) | 311.6 | 242 ms / 46.8 s |

- Shared flags for all three: `--max-num-batched-tokens 8192`, the soundfile-decode plugin, `OMP_NUM_THREADS=1`,
  `VLLM_MAX_AUDIO_PREPROCESS_WORKERS=8`, 4 load-generator processes.
- A lever was kept only with >= 5 % more throughput at N = 256 and <= 5 % slower single requests. An FP8 KV cache gave
  Rumble +15 % but slowed single requests by 21 %, so it is not used.
- An unpadded Slim Voxtral serving variant failed its pre-registered accuracy gate. It appears only as labelled raw
  results in `best_per_model.json`, not in any claim.

| speed as a multiple of Whisper vLLM | Rumble | Slim Voxtral |
|---|---|---|
| like-for-like: one clip (batch 1) | 3.5x | 1.6x |
| like-for-like: 256 at once | 4.7x | 1.03x |
| like-for-like: audiobooks | 3.0x | 1.3x |
| at its best: 256 at once | 6.2x | 1.06x (NVFP4 1.02x) |
| at its best: one clip | 3.7x | 1.7x (NVFP4 2.6x) |

Why the serving numbers were re-measured: the first server runs (Whisper 279.5, Slim 311.5, Rumble 1,569 audio
s/s; kept in `results/raw/users_at_once/`, superseded) left two artefacts.
- vLLM 0.34 picks `--max-num-batched-tokens` 2048 on this GPU. That number is also its encoder budget, so the
  Whisper engine could start only one 1,500-token clip per step: same job, 278.6 -> 322.6 audio s/s at 8192
  (`results/serving/batch_budget_sweep.json`).
- Its `/v1/audio/transcriptions` endpoint (Whisper, Voxtral) retried a failing torchcodec/FFmpeg load on every request:
  about 53 ms of CPU per request vs 0.7 ms with soundfile, with bit-identical waveforms
  ([bench/plugins/sf_transcription](bench/plugins/sf_transcription/README.md)).
- Rumble uses the chat endpoint and was affected by neither. The model order did not change.

Other engines on the same GPU ([engines/ENGINES.md](engines/ENGINES.md)):
- Whisper on TensorRT-LLM 1.3.0 with its overlap scheduler ties vLLM on single clips (283.3 vs 283.8 ms, SVQ WER 18.27
  vs 18.25). In-process it is 3-12 % faster at 8-128 requests at once and 2 % slower at 256, and it has no HTTP
  transcription endpoint.
- Every other engine at its best setting takes 1.15-1.85x as long as vLLM per clip: TensorRT-LLM 1.2.1, transformers,
  faster-whisper, and SGLang for Rumble. vLLM is the best engine overall.

| claim | command (after REPRODUCE.md steps 1-3) | result file |
|---|---|---|
| accuracy, SVQ / code-mixed / no-speech | `bash bench/run_local.sh accuracy && bash bench/run_local.sh score-accuracy` | `$WORK_DIR/acc_scores.json`, `hyp_agreement.json` vs `results/per_utterance/` |
| code-mixed WER from public references (CPU) | `python tools/codemix_refs_from_hf.py --out DIR`, then `bench/score_accuracy.py --dir DIR --check ...` (data/README.md) | published code-mixed WER / CER / intervals |
| audiobooks WER + wall time | `bash bench/run_local.sh serving && bash bench/run_local.sh score-speed` | `$WORK_DIR/longform_scores.json` vs `results/serving/like_for_like.json` (`longform_published`) |
| batch-1 latency | `bash bench/run_local.sh latency && bash bench/run_local.sh score-speed` | `$WORK_DIR/speed_scores.json` vs `results/raw/latency/` |
| serving, like-for-like | `bash bench/run_local.sh serving && bash bench/run_local.sh score-speed` | `$WORK_DIR/speed_scores.json` vs `results/serving/like_for_like.json` |
| serving, each at its best | `MODE=best bash bench/run_local.sh serving && MODE=best bash bench/run_local.sh score-speed` | `$WORK_DIR/best/speed_scores.json` vs `results/serving/best_per_model.json` |
| other engines | recipes in `engines/ENGINES.md` (not scripted) | `engines/ENGINES.md` tables |
| Kaggle appendix | `bench/decode_accuracy.py` + `bench/decode_whisper_hf.py` on the competition data (not scripted, see data/README.md) | `results/rumble_vs_whisper/TUG_SCORES.json` |
| every published number from the shipped files | `bash tools/verify_published.sh` (CPU) | prints `VERIFY: all recomputed numbers match` |

## Hardware and software

- A single NVIDIA GPU (exact configuration not disclosed because of infrastructure constraints); CUDA 13.2 driver
  API, PyTorch cu130 build, Python 3.12.15. Within each comparison every model had the same GPU, CPU and RAM.
- vLLM 0.34.0, torch 2.14.0, transformers 5.22.2, mistral_common 1.13.1, flashinfer-python 0.7.3; faster-whisper 1.2.1,
  CTranslate2 4.9.1; scoring: jiwer 4.0.0, numpy 2.3.5. Pinned lists: [env/](env/).
- Server flags (every model): `bench/launch_server.sh`, including `--max-num-batched-tokens 8192` and the
  soundfile-decode plugin (`bench/plugins/sf_transcription`, loaded via `PYTHONPATH`); model-format flags only where
  needed (Voxtral: `--tokenizer-mode mistral --config-format mistral --load-format mistral`; Whisper:
  `--max-model-len 448`). Modes and best-per-model flags: [bench/README.md](bench/README.md).

## Fairness: how the comparison was kept even

- Same audio: every accuracy decode goes through one audio path (load, downmix, 16 kHz, pieces <= 25 s cut in pauses,
  PCM16 staging) taken from the public `bengali-asr-benchmark` harness, so all models read identical pieces. Audiobooks:
  the same frozen VAD pieces (`data/longform/pieces/`) for every model and server.
- Same decoding policy: greedy for every vLLM arm, model-card prompts, a per-piece token cap that only binds on runaway
  loops; Whisper also with beam 4 (faster-whisper) and with the Kaggle-notebook fp32 recipe as sensitivity checks.
- Same scorer: one frozen normaliser (`bench/bnnorm.py`, punctuation + NFC only) for reference and hypothesis; view D
  collapses >= 4 consecutive copies of a 1-4 word n-gram per piece for EVERY model (no model looped on the headline sets).
- Paired statistics: stratified cluster bootstrap (speakers, else sentences), the same resampled clusters for every
  model, 10,000 draws, fixed seed.
- Timing: a fresh engine per run, ABBA block order within a job, a check that no other process uses the GPU before and
  after every run, the workload copied to local disk; ratios are taken within a job against the same job's Rumble runs.
- Prefix caching and vLLM's multimodal processor cache are off in every run (repeated clips must not hit a cache).

## Known limitations and what is NOT claimed

- One GPU type. GPU-to-GPU bf16 drift seen on other hardware: 92-100 % identical
  transcripts and corpus WER within about 0.4.
- Code-mixed references: the published references are the original SPRING-INX / MUCS transcripts with their Latin-script
  English words transliterated into Bengali script by our own conversion step. They are published with the audio in
  the test-set dataset ([ehzawad/bengali-stt-benchmark-testsets](https://huggingface.co/datasets/ehzawad/bengali-stt-benchmark-testsets),
  configs `codemix_spring`, CC BY 4.0, and `codemix_lectures_mucs`, CC BY-SA 4.0). All 3,919 match the pinned
  hashes, and with them the published code-mixed WER, CER and intervals are recomputed exactly
  (`tools/codemix_refs_from_hf.py`, data/README.md).
- Reference text in this repository only for SVQ (CC BY 4.0); other sets ship ids, hypotheses and per-utterance error
  counts. The dataset carries the text and audio wherever the source licence allows it.
- Mixed panel: the 148 Karya (sanmati-stories) clips were removed from the per-utterance files (licence KPL
  BY-NC-SA-FS); their summed error counts keep the published full-panel WER / CER recomputable (data/README.md).
- Not publicly available: the Kaggle validation audio (competition rules), 862 clips of the mixed panel (Common Voice,
  RESPIN, Karya: ids only), the 2 YouTube audiobooks and their 149 quiet stretches (ids and rebuild scripts only), and
  the exact speed workloads. Those mix public test-set clips with mixed-panel clips; `data/build/build_workloads.py`
  builds duration-matched public substitutes. On them the Whisper ratios to Rumble come out 7-10 % higher than
  published, because the substitute clips change each model's output length differently (REPRODUCE.md section 6).
- The batch-1 harness `bench/latency_b1.py` consolidates the per-model harnesses that produced the published runs (their
  batch-1 path only; extra experimental options removed). Paths were made configurable in every script. A clean re-run
  of REPRODUCE.md on the same GPU type (fresh environments, downloaded and hash-checked models, rebuilt test sets) gave
  SVQ WER 16.97 / 16.43 / 18.25 / 18.26 (within 0.01 of the table above, same paired intervals), 100 % identical
  hypotheses for Rumble and Whisper vLLM on every rebuildable set, 97.2-100 % for Slim Voxtral and 98.8-99.9 % for
  faster-whisper, audiobook WERs within 0.05 of the table above, and ran every latency, server and long-audio step
  without errors (that check predates the decode plugin, so it did not re-measure the published serving numbers).
- Whisper on vLLM runs in bf16 (vLLM downcasts the fp32 checkpoint); faster-whisper runs in fp16; the HF recipe in fp32.
- Serving numbers move about +-3 % between hosts and sessions (CPU-bound Rumble the most); compare models within one
  file of `results/serving/`, which each come from one job.
- Not claimed: anything about other languages, other GPUs, streaming latency, or speaker-level fairness.

## Repository map

- `bench/` inference + scoring code and the soundfile-decode plugin ([bench/README.md](bench/README.md)); `data/`
  test-set manifests and rebuild scripts ([data/README.md](data/README.md)); `results/` published scores, serving
  results and per-utterance / per-run files ([results/README.md](results/README.md)); `figures/` the share images and
  their generator ([figures/README.md](figures/README.md)); `engines/` the alternative-engine comparison
  ([engines/ENGINES.md](engines/ENGINES.md)); `env/` pinned environments and the model download script; `tools/` the
  CPU verification scripts.

Added after the release: two CTC decoders (`bench/decode_ctc.py`, `bench/longform_ctc.py`) and the FLEURS Bengali
test split (`data/build/build_fleurs.py`, `bench/score_extra.py`); how to run them: [REPRODUCE.md](REPRODUCE.md),
section 7. The tables above do not include them.

## License

Code and documentation: MIT, Copyright (c) 2026 Emrul Hasan Zawad ([ehzawad](https://github.com/ehzawad)). The model
weights keep their own licences (table above). Test-set material keeps its source licence (data/README.md).
