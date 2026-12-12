# The evidence behind every claim on the images (vLLM 0.34)

Each row names the claim, the file in this repository that backs it, and why it is worded the way it is. Paths are
relative to the repository root. The numbers are typed into `make_images.py` (`DATA`, `BEST`).

## 0 One-page overview (iPhone Pro screenshot size, 1206 x 2622 px)

- Same numbers as images 1-6.
- Speed is shown as "times as fast as Whisper" (Whisper = 1x), with the measured values printed under each label:
  - one clip = Whisper ms / model ms: 285.7 / 81.2 = 3.5x, 285.7 / 182.6 = 1.6x;
  - 256 at once = model audio s/s / Whisper: 1,497.5 / 321.1 = 4.7x, 329.6 / 321.1 = 1.03x;
  - audiobooks = Whisper s / model s: 47.5 / 15.8 = 3.0x, 47.5 / 35.8 = 1.3x.
- The each-at-its-best table shows the measured values, not multiples (owner's request): 256 at once 1,922 / 331 /
  317 / 312 audio s/s, one clip (median) 66 / 146 / 92 / 242 ms, audiobooks 14.8 / 38.0 / 38.7 / 46.8 s for Rumble /
  Slim bf16 / Slim NVFP4 / Whisper (`best_per_model.json`). The audiobook WER row is left out, because these runs'
  WERs differ slightly from the accuracy card's decodes.
- Hardware line at the top (a single NVIDIA GPU; exact configuration not disclosed because of infrastructure
  constraints); each speed card says that every model had the same CPU and RAM; repository link in the footer.
- An earlier "882x faster than real time" bar was replaced, because its reference (real time) was not obvious.
- Licences are on image 5. The unpadded Voxtral variant is not shown (see 6).

## 1 Accuracy on three test sets

| claim on the image | evidence | why it is stated this way |
|---|---|---|
| SVQ WER 16.97 / 16.44 / 18.25 (5,300 clips) | `results/xarch/XAB_SCORES.json` `accuracy`; per clip in `results/per_utterance/svq/` | identical pieces, normaliser and repeat collapse (view D) for every model |
| Code-mixed WER 26.85 / 26.16 / 33.30 (1,301 clips) | same file; `results/per_utterance/cm_spring/`; references in the Hugging Face test-set dataset | source credit on the image: SPRING-INX Bengali (SPRING Lab, IIT Madras), CC BY 4.0 |
| Slim 0.5 better than Rumble (CI 0.2-0.8), Whisper 1.3 worse (CI 0.8-1.8) on SVQ; 0.7 (0.2-1.1) and 6.5 (5.3-7.6) on code-mixed | paired stratified cluster bootstrap, 10,000 draws (`bench/score_accuracy.py`) | the intervals exclude zero, so "small but significant" is allowed |
| Long audio 20.01 / 18.62 / 20.38, no winner highlighted | `XAB_SCORES.json` `longform` (accuracy decodes) | only 4 recordings and book-text references: no interval, so no bold "best" |
| "In a separate paired run (Rumble 20.10, Whisper 20.38) the difference was not significant" | `results/rumble_vs_whisper/RESULTS.md` | the interval belongs to the 20.10 decode, so it is attributed to that run, not to the bars |
| "about 4.3x the parameters" | weights headers: 1,830,490,112 vs 423,387,648 | replaced an earlier "4x" |

## 1b No-speech test and fairness notes

| claim | evidence | why |
|---|---|---|
| 0 % / 0 % / 100 % of 1,099 no-speech clips get words | `XAB_SCORES.json` `nospeech`; `results/per_utterance/nospeech/`; 0 decode failures | the model alone, no voice-activity filter, the same for all |
| Whisper's own gate also fails (no-speech probability 0.00 on every clip) | faster-whisper beam 4 with its default gate (`results/rumble_vs_whisper/RESULTS.md`) | answers "just use Whisper's built-in gate" |
| Greedy does not handicap Whisper (beam 4 differs by 0.01 / 0.37 / 0.11 WER) | `results/rumble_vs_whisper/RESULTS.md`, `TUG_SCORES.json` | scoped to these three sets |
| Kaggle validation not shown; Whisper about 0.4 WER ahead of Rumble there, the interval includes zero | `TUG_SCORES.json` (1,418 clips) | disclosed so that the choice of test sets cannot be called cherry-picking |

## 2 One clip at a time (measured in-process, so the server decode issue does not apply)

| claim | evidence | why |
|---|---|---|
| Averages 81 / 183 / 286 ms; buckets 43 / 70 / 131, 95 / 158 / 296, 146 / 279 / 432 ms | `XAB_SCORES.json` `latency`; raw runs in `results/raw/latency/`; 600 clips, 4 A-B-B-A runs per arm | the same staged audio and timing boundaries for every model |
| Slim 2.25x and Whisper 3.50x as long (paired) | ratio against the Rumble runs inside the same job (`bench/score_speed.py`) | ratios, not divided means, because jobs differ slightly |
| Why: 30-s padding (Whisper and Voxtral, by design) and about 2.6x more tokens for Whisper (90 vs 34 per clip on this set) | tokens per clip in the same runs | explains the gap without blaming the harness |
| Whisper on its fastest engine tested: vLLM 285 ms vs faster-whisper 504 ms greedy / 655 ms beam 4 | `results/rumble_vs_whisper/RESULTS.md` section 7 (one paired run, all three engines); more engines in `engines/ENGINES.md` | shows that the engine choice did not handicap Whisper |
| Slim 4-bit build: 105 ms (1.29x Rumble) | the same latency matrix | the deployable faster Slim option |

## 3 Many requests at once (like-for-like)

| claim | evidence | why |
|---|---|---|
| Audio s/s at 1 / 4 / 16 / 64 / 256: Rumble 160 / 406 / 856 / 1,319 / 1,498; Slim 71 / 165 / 253 / 291 / 330; Whisper 43 / 117 / 206 / 282 / 321 | `results/serving/like_for_like.json` (`published`): one job on one GPU, 2 sessions per model, batch budget 8,192, soundfile decode plugin for all | supersedes the first run, which (a) left vLLM's 2,048-token default, so Whisper could encode one clip per step, and (b) made Whisper and Voxtral pay a decode retry on every request (`results/serving/batch_budget_sweep.json`, `bench/plugins/sf_transcription/README.md`) |
| Rumble 4.5x Slim and 4.7x Whisper at 256; Slim ahead of Whisper at every load | the same run (1,497.5 / 329.6 / 321.1) | the ratio is stated at a named load, not as a general claim |
| Median / slowest-5 % latency at 256: Rumble 1.9 / 3.7 s, Slim 6.2 / 20.2 s, Whisper 7.4 / 19.2 s | the same run | p95 is shown because the larger batch budget lowers the median but raises the tail |
| Whisper dashed with diamonds; zoom panel | layout choice | Slim and Whisper overlap at full scale |

## 4 Long audio (like-for-like)

| claim | evidence | why |
|---|---|---|
| 3.87 h in 15.8 / 35.8 / 47.5 s (mean of two runs) | `like_for_like.json` `longform_published`: frozen pieces, up to 64 requests at once | WER unchanged by the server settings (Rumble 20.07-20.12, Slim 18.64-18.66, Whisper 20.35-20.37) |
| "about 880x faster than real time" | 13,932 s of audio / 15.8 s = 882x | rounded down |
| Audiobook list (titles, authors, lengths, sources) | `data/longform/RECORDINGS.json` | an earlier wording, "four public-domain readings from Wikimedia Commons", was wrong for two of them |
| No single-book (Pather Panchali) column | it came from the first run and was not re-measured | no stale numbers on a final image |

## 5 Summary

| row | evidence |
|---|---|
| Parameters 423 M / 1.8 B / 764 M | weights headers (423,387,648 / 1,830,490,112 / 763,857,920) |
| Weights in GPU memory 0.81 / 3.43 / 1.42 GiB | vLLM load log (`results/xarch/SUMMARY.md`, `results/rumble_vs_whisper/RESULTS.md` section 8) |
| Download 0.85 / 3.66 / 3.06 GB (Whisper's file is 32-bit) | `XAB_SCORES.json` `size_bytes` |
| WER rows, no-speech row | the sources of images 1 and 1b |
| Latency 81 / 183 / 286 ms | the source of image 2 |
| Max throughput 1,498 / 330 / 321; 3.87 h in 15.8 / 35.8 / 47.5 s | `like_for_like.json` (images 3 and 4) |
| Licences | model pages: ehzawad research-only, non-commercial (gated); Tugstugi Apache-2.0 |

## 6 Each model at its best

| claim | evidence | why |
|---|---|---|
| Same GPU, CPU and RAM for every arm | `results/serving/best_per_model.json`: one GPU per job, 2 runs per arm, long-form pass included | only the per-model serving levers differ |
| Rumble best: 16-bit, 4 API servers, 1,922 audio s/s at 256, 66 ms single clip, 14.8 s audiobooks | `best_per_model.json` (`arms.R16`, `screens`): baseline about 1,750; 4 API servers 1,957 in the screen | Rumble was CPU-bound (API servers about 2.4 cores, GPU about 80 % busy) |
| 8-bit KV cache not used | screen: +15 % at 256 (2,245) but single-clip p95 +21 % (189 vs 156 ms) | fails the pre-set screen rule (>= 5 % gain, <= 5 % single-request slowdown) |
| Rust front end not used | it refuses the processor-cache-off flag that the benchmark requires (the server did not start) | not runnable under identical conditions |
| Slim bf16 best: 331 at 256, 146 ms single clip, 38.0 s audiobooks (WER 18.63); 4 API servers +0.4 %, stream-interval 4 +0.9 %, both rejected | `best_per_model.json` (`arms.VS16`, `vs16_job`): separate job, same harness and conditions, TW anchor within 1.6 %, weights match the released repo | the released 16-bit model |
| Slim NVFP4 build: 317 at 256, 92 ms single clip, 38.7 s audiobooks | `best_per_model.json` (`arms.VS4`) | NVFP4 accuracy: SVQ 16.37 vs 16.44 (bf16), code-mixed 26.10 vs 26.16 (`XAB_SCORES.json`) |
| Whisper best: vLLM with batch budget 8,192, 312 at 256, 242 ms single clip, 46.8 s audiobooks | Whisper screens: 16,384, util 0.92, 4 API servers and stream-interval 4 all within 1 % | GPU-bound at 100 %; faster-whisper is slower (504 vs 285 ms per clip) |
| "about 6x" | 1,922 / 331 = 5.8, 1,922 / 312 = 6.2 | rounded |

- Not shown: an unpadded Slim Voxtral serving variant reached 646 audio s/s at 256 (72 ms, 25.2 s audiobooks; 4-bit).
  It failed its pre-registered accuracy gate: the SVQ paired 95 % upper bound was +0.25 WER (bf16: +0.29) against a
  +0.20 limit, with one new looping clip. It stays only as labelled raw results (`best_per_model.json`,
  `VS4-unpadded` / `VS16-unpadded`).
- Other engines, same GPU, vLLM in the same job (`engines/ENGINES.md`):
  - Whisper on TensorRT-LLM 1.3.0 with its overlap scheduler ties at batch 1 (283.3 vs 283.8 ms, 600 clips; SVQ
    18.27 vs 18.25).
  - In-process it is 3-12 % faster at 8-128 requests at once and 2 % slower at 256 (299.6 vs 305.5). It has no
    HTTP transcription endpoint, and it uses a setting that NVIDIA's own Whisper tests disable.
  - Default TensorRT-LLM 1.3.0 is 1.22x slower, 1.2.1 engines 1.15x, transformers 1.55x and faster-whisper 1.8x.
  - Slim Voxtral on transformers is 1.85x slower; SGLang has no Voxtral transcription mode.
  - Rumble is 1.54x slower on SGLang and 1.8x on transformers.
  - Conclusion: vLLM is the best engine overall for all three.

## Repository check (clean install on the same GPU type)

- A clean re-run of `REPRODUCE.md` reproduced SVQ WER 16.97 / 16.43 / 18.25 (published 16.97 / 16.44 / 18.25).
- Transcripts were 100 % identical for Rumble and Whisper and 97-99 % for Slim. Long-form WER was within 0.04. The
  server runs completed without errors.
- Batch-1 ratios on the public substitute workload: Slim 2.23x (published 2.25x) and Whisper 3.74x (published 3.50x).
  The published workload includes non-public clips, and the substitute clips shorten Rumble / Slim outputs by about
  15 % but Whisper's by only about 5 % (`REPRODUCE.md` section 6).
