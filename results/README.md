# Results (RTX A6000)

| path | what | produced by | recomputed by |
|---|---|---|---|
| `xarch/XAB_SCORES.json` | all three-model scores: accuracy (`accuracy_a6000`, `nospeech_a6000`), batch-1 latency (`latency`), first-release concurrency (`concurrency`, superseded), audiobooks (`longform`; server wall times superseded), A6000 drift check (`drift`), file sizes | the original scoring script (run-folder names shortened, job ids removed) | `bench/score_accuracy.py`, `bench/score_speed.py`, `bench/longform_score.py` |
| `xarch/SUMMARY.md` | phone-sized tables of the above | `bench/report_xarch.py xarch/XAB_SCORES.json xarch/SUMMARY.md RTX_A6000` | same command |
| `rumble_vs_whisper/RESULTS.md` | two-model detail report: Whisper variants, Kaggle appendix, additional panel | written from the JSON files next to it | |
| `rumble_vs_whisper/TUG_SCORES.json` | two-model accuracy (all sets, all Whisper variants) | | Kaggle subset: `bench/score_accuracy.py --check-tug` |
| `rumble_vs_whisper/TUG_SPEED.json` | earlier offline speed harness (batch-1 + offline batched; batched numbers superseded) | | |
| `per_utterance/<set>/<ARM>.jsonl` + `refs.jsonl` | every published accuracy decode: per utterance the raw text of every 25-s piece, finish reasons, view-D error counts | `bench/export_predictions.py` | `bench/score_accuracy.py` (exact) |
| `raw/latency/<cell>_RTX_A6000/` | every batch-1 run: per clip ms, tokens, finish reasons (no text) | `bench/latency_b1.py` via `bench/latency_matrix.sh` | `bench/score_speed.py` (exact) |
| `raw/concurrency/RTX_A6000_<ARM>/` | SUPERSEDED first server runs (see below): every load-test session, per level throughput, latency percentiles, TTFT, memory, CPU | `bench/loadgen.py` via `bench/serve_bench.sh` (`MODE=previous`) | `bench/score_speed.py` (exact) |
| `longform/rows_RTX_A6000_*.json` | audiobook hypotheses, piece counts, wall times (server runs `_r1/_r2`: SUPERSEDED wall times, see below; accuracy decodes `accuracy-decode_*`, untimed, current) | `bench/longform_run.py` | `bench/longform_score.py` (exact, needs the book texts) |
| `serving/like_for_like.json` | **published** serving numbers (images 3-5): throughput, latency, long-form wall time and WER per session | see "Serving" below | |
| `serving/best_per_model.json` | each model at its best (image 6), with every screened lever | see below | |
| `serving/batch_budget_sweep.json` | Whisper batch-budget sweep that found the 2048-token limit (all three models, before the decode fix) | see below | |

Arm codes: R16 Rumble-2-Flash-bn bf16, R8 its FP8 build, VS16 Voxtral-Mini-Slim-bn bf16, VS4 its NVFP4 build, TW Tugstugi
Whisper-medium on vLLM (greedy), TC4 the same on faster-whisper beam 4, TCG faster-whisper greedy, THF the HF
transformers Kaggle-notebook recipe (fp32 beam 4, Kaggle subset only).

Reference text in `per_utterance/` only for SVQ (CC BY 4.0); other sets carry `"ref": null` and the per-utterance
counts `D = [word errors, reference words, char errors, reference chars]`, pinned by `ref_norm_sha1`. The code-mixed
references are published in the test-set dataset on Hugging Face (`../data/README.md`).

`per_utterance/mixed_panel/` holds 1,769 of the panel's 1,917 clips: the 148 Karya (sanmati-stories) clips were removed, because
their licence (KPL BY-NC-SA-FS) does not fit a public release. `mixed_panel/removed_karya.json` keeps their ids and per-model
summed error counts, so `score_accuracy.py --check` still recomputes the published full-panel WER / CER exactly (its
intervals are not recomputable; on the 1,769 shipped clips: Rumble 22.03, Slim Voxtral 22.02, Whisper vLLM 28.34).

## Serving (vLLM 0.34 OpenAI-compatible server, one RTX A6000)

Closed-loop load test (`bench/loadgen.py`, the 1,200-clip concurrency workload in a fixed order, N = 1, 4, 16, 64, 256,
12 s warm-up + 30 s window), then the long-form pass (4 audiobooks, 3.87 h, frozen pieces, 64 in flight). Two sessions
per model in A-B-B-A order in one job. Model codes as above.

- **`serving/like_for_like.json`: the published numbers** (images 3, 4 and 5; `bash bench/run_local.sh concurrency`,
  `MODE=like`). Every model runs with the same flags, including `--max-num-batched-tokens 8192` and the soundfile-decode
  plugin (`bench/plugins/sf_transcription`), on 6 CPU cores and 16 GB RAM with 2 load-generator processes.
  - `models.<ARM>.published`: per level audio-s/s, p50 / p95 / TTFT ms, API CPU cores, GPU %.
  - `longform_published`: the long-form wall time and WER / CER of each session.
  - Same-job control: one session each for Whisper and Slim Voxtral at 8192 without the plugin
    (`same_job_8192_no_plugin`).
  - The batch-budget job's curves are copied in for comparison (`budget_sweep_job_*`).

  | at N = 256 | audio-s/s | p50 / p95 s | 3.87 h audiobooks |
  |---|---|---|---|
  | Rumble | 1,497.5 | 1.9 / 3.7 | 15.8 s |
  | Slim Voxtral | 329.6 | 6.2 / 20.2 | 35.8 s |
  | Whisper vLLM | 321.1 | 7.4 / 19.2 | 47.5 s |

- **`serving/best_per_model.json`: each model at its best** (image 6; `MODE=best`). One A6000 with 12 CPU cores and
  24 GB RAM for every arm, `OMP_NUM_THREADS=1`, `VLLM_MAX_AUDIO_PREPROCESS_WORKERS=8`, 4 load-generator processes.
  - Rumble: 4 API servers. Slim Voxtral bf16 (VS16) and its NVFP4 build (VS4): no lever helped (GPU 100 % busy).
    Whisper: `--max-num-batched-tokens 8192`. All of them also get 8192 and the plugin.
  - Peaks at N = 256: Rumble 1,922.2, Slim Voxtral bf16 331.2, Slim NVFP4 316.9, Whisper 311.6 audio-s/s. Audiobooks:
    14.8 / 38.0 / 38.7 / 46.8 s. One clip (p50): 66 / 146 / 92 / 242 ms.
  - VS16 was measured later in a separate job with the same harness and conditions (`vs16_job`: screens, the TW
    anchor within 1.6 % of its published numbers, and a weights check against the released repo).
  - `screens` holds every lever tried. A lever was kept only with >= +5 % at N = 256 and <= 5 % slower N = 1 p95. An
    FP8 KV cache gave Rumble +15 % but a 21 % slower single-request p95, so it was rejected.
  - The two `*-unpadded` Slim Voxtral arms (a separate unpadded-serving plugin, not in this repository) failed their
    pre-registered accuracy gate (SVQ paired upper bound +0.25 / +0.29 WER vs a +0.20 limit). They are kept here as
    raw results with that label and are not used in any claim or image.
  - Peaks move about +-3 % between hosts, so compare arms within this file, not across files.
- **`serving/batch_budget_sweep.json`: why the first server numbers were replaced.**
  - vLLM 0.34 picks `--max-num-batched-tokens` 2048 on a 48 GB card. That number is also its encoder budget, and a
    Whisper clip is 1,500 encoder tokens, so the engine could start only one new Whisper request per step.
  - Same job, 2 sessions each, default vs 8192, peak audio-s/s: Whisper 278.6 -> 322.6 (+15.8 %), Slim Voxtral
    318.4 -> 332.0 (+4.3 %), Rumble 1,530.9 -> 1,546.8 (+1.0 %).
  - `whisper_diagnostic` is the Whisper-only sweep (1 API server, 4096, 8192, 16384). 16384 equals 8192, and 1 API
    server is 10 % worse.
  - `previous_release` holds the first published curves.
- **Superseded:** `raw/concurrency/`, the server rows in `longform/` (`rows_RTX_A6000_<ARM>_r<k>.json`) and the
  `concurrency` / server `longform` entries of `xarch/XAB_SCORES.json`. They come from the first server runs, which
  had vLLM's default batch budget and no decode plugin. They are kept, and `tools/verify_published.sh` still checks
  them, but the published serving numbers are `serving/like_for_like.json`. Accuracy, batch-1 latency and the
  accuracy-decode audiobook WERs are not affected.
- The serving JSONs are aggregates (means over sessions). The per-session raw files of these runs are not in this
  repository.
