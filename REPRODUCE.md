# Reproduce

Everything runs on one Linux machine with one NVIDIA RTX A6000 (48 GB), CUDA driver >= 13.0, Python 3.12, about
45 GB of disk (models 16 GB, environments 14 GB, test sets 6 GB, runs). No job scheduler is needed: every step is a
plain command.
Times are for one A6000 and 4 CPU cores.

## 0. Verify the published numbers from the shipped files (CPU only, 1 minute)

```bash
python3 -m venv ~/venvs/score && ~/venvs/score/bin/pip install -r env/requirements-score.txt
PY=~/venvs/score/bin/python bash tools/verify_published.sh
```
Recomputes every accuracy number (WER, CER, paired bootstrap intervals, no-speech counts, Kaggle appendix) from
`results/per_utterance/`, and every batch-1 latency and concurrency number from `results/raw/`, and compares them with
`results/xarch/XAB_SCORES.json` / `results/rumble_vs_whisper/TUG_SCORES.json`. Expected last line:
`VERIFY: all recomputed numbers match the published files`. The long-form check runs too once the book texts exist
(step 3c, then `LF_REFS=$DATA_ROOT/longform/refs`). The mixed panel ships 1,769 of its 1,917 clips (148 Karya clips
removed for licence reasons); its published WER / CER are checked through the removed clips' summed counts.

Code-mixed WER from the public references (the converted references are published in the Hugging Face test-set
dataset; reads only the id / reference columns):
```bash
~/venvs/score/bin/pip install pyarrow fsspec aiohttp
~/venvs/score/bin/python tools/codemix_refs_from_hf.py --out ~/cm_refs      # checks all 3,919 against the pinned hashes
cd bench && ~/venvs/score/bin/python score_accuracy.py --dir ~/cm_refs --out ~/cm.json --check ../results/xarch/XAB_SCORES.json
```
Expected: `REFS: all references match the pinned hashes`, then `CHECK: OK, every compared number matches`.

## 1. Environments (15 minutes)

```bash
python3.12 -m venv ~/venvs/vllm034
~/venvs/vllm034/bin/pip install -r env/requirements-vllm.txt          # vLLM 0.34.0, torch 2.14.0 (CUDA 13 wheels)
python3.12 -m venv ~/venvs/fwhisper
~/venvs/fwhisper/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
~/venvs/fwhisper/bin/pip install -r env/requirements-fwhisper.txt     # faster-whisper 1.2.1, CTranslate2 4.9.1
cp bench/config.env.example bench/config.env   # edit DATA_ROOT, MODEL_DIR, WORK_DIR, VLLM_ENV, FW_ENV
source bench/config.env
```
Exact versions of everything that was installed: `env/freeze-vllm.txt`, `env/freeze-fwhisper.txt`. If `silero-vad`
pulls an unwanted torch into the faster-whisper env, install it with `--no-deps` (only its bundled JIT model file is used).
The soundfile-decode plugin needs no install: `bench/launch_server.sh` puts `bench/plugins/sf_transcription` on
`PYTHONPATH` (`SF_PLUGIN=1`, the default). Don't `pip install` it into the vLLM env if you also want plugin-off runs
(see its README).

## 2. Models (10-20 minutes, 16 GB)

The two ehzawad repos (and their FP8 / NVFP4 versions) are gated: open each model page on Hugging Face, accept the
licence, create a read token, then:
```bash
export HF_TOKEN=...            # your read token
bash env/download_models.sh    # pinned revisions -> $MODEL_DIR/{Rumble-2-Flash-bn,...}; converts Whisper to CTranslate2 fp16
```
The script ends with `sha256sum -c env/model_sha256.txt`: the four ehzawad files and the Whisper safetensors must match
the benchmarked weights. The CTranslate2 `model.bin` hash can differ with another converter version (the decodes are
expected to agree anyway).

## 3. Test sets (about 1 hour, mostly downloads)

```bash
source bench/config.env
P=$VLLM_ENV/bin/python
python3.12 -m venv ~/venvs/ytdlp && ~/venvs/ytdlp/bin/pip install "yt-dlp[default]"   # for the 2 YouTube audiobooks (own env, kept out of the vLLM env)
$P data/build/build_svq.py                 # a) Google SVQ, 5 Bengali units, 5,300 clips; checks every id + reference
$P data/build/build_codemix.py             # b) SPRING-INX code-mixed (HF parquet) + MUCS 2021 blind (OpenSLR 104): audio + ORIGINAL transcripts
$P data/build/build_longform.py --ytdlp ~/venvs/ytdlp/bin/yt-dlp   # c) 4 audiobooks (Commons + YouTube), 16 kHz, trim, sha256 checks
#    + the 4 book texts into $DATA_ROOT/longform/refs/ (commands in data/longform/README.md; checked by sha256)
$P data/build/build_nospeech_subset.py     # d) the 299 audiobook non-speech clips of the no-speech set (int16 sha256 checks)
$P data/build/build_workloads.py           # e) speed workloads: duration-matched public substitutes (see data/README.md)
```
Each builder prints how many frozen ids it rebuilt and whether references / audio hashes match. `build_svq.py` must
report 0 missing and 0 reference mismatches; otherwise the dataset changed upstream and the SVQ numbers are not
comparable. Code-mixed references are the original transcripts here, so those sets are compared through hypothesis
agreement, not WER (README, "Known limitations").

## 4. Smoke run (about 30 minutes on one A6000, after steps 1-3)

```bash
source bench/config.env
bash bench/run_local.sh smoke
```
- accuracy: the first 50 SVQ clips and 50 no-speech clips for Rumble, Slim Voxtral, Whisper vLLM and Whisper CT2 beam 4;
  then `compare_hyps.py` against the published hypotheses (`$WORK_DIR/smoke/hyp_agreement.json`).
  Expect >= 90 % identical hypotheses per model and `wer_vs_published_text` below about 1.
- batch-1 latency: 50 clips, 2 ABBA blocks, Rumble / Slim Voxtral / Whisper vLLM (`$WORK_DIR/smoke/speed_scores.json`).
  Expect ratios near 2.2x (Slim) and 3.7x (Whisper) of Rumble on the public substitute workload (published, on the
  original workload: 2.25x and 3.50x; see section 6); absolute ms within about 15 % of the published values.
- servers: one session per model, concurrency N = 1 and 16 (15 s windows), and the first audiobook (65 min, 64 pieces in
  flight). The long-form scorer needs all 4 recordings, so the smoke run only checks that the pipeline completes.
- every smoke output goes to `$WORK_DIR/smoke/`, so the full runs below never resume (or score) the 50-clip parts.

## 5. Full runs, one command per claim

```bash
source bench/config.env
bash bench/run_local.sh accuracy          # ~2.5 h: SVQ + code-mixed + no-speech, 4 arms (QUANT=1 adds the FP8 / NVFP4 arms)
bash bench/run_local.sh score-accuracy    # SVQ WER/CER vs published (tolerance 0.5 WER), hypothesis agreement on every set
bash bench/run_local.sh latency           # ~1.5 h: 600 clips, ARMS="R16 VS16 TW TC4", 4 ABBA blocks
bash bench/run_local.sh concurrency       # ~1.5 h: like-for-like, R16 VS16 TW, 2 sessions each (A B C C B A), N = 1,4,16,64,256, + audiobooks
bash bench/run_local.sh score-speed       # latency, concurrency and long-form tables from your runs
MODE=best bash bench/run_local.sh concurrency   # each model at its best: R16 (4 API servers), VS16, VS4, TW; give it 12 CPU cores
MODE=best bash bench/run_local.sh score-speed   # -> $WORK_DIR/best/speed_scores.json
```
Whisper beam-4 long-audio wall time runs inside `concurrency` (faster-whisper in-process). The Kaggle appendix and the
additional panel need data that is not public (data/README.md); their decoders are `bench/decode_accuracy.py` and
`bench/decode_whisper_hf.py`.

## 6. What "reproduced" means here

| quantity | expected agreement with results/ |
|---|---|
| SVQ WER / CER, same GPU type | within 0.4 WER per model; differences between models keep their sign and interval |
| hypotheses (any set) | >= 92 % identical after normalisation, WER vs published text <= 1 |
| no-speech | Rumble and Slim Voxtral 0 non-empty, Whisper non-empty on every clip |
| batch-1 latency | on the original workload: ratios to Rumble within their published intervals. On the public substitute (step 3e) a clean re-run on an RTX A6000 gave Slim Voxtral 2.23x [2.19, 2.26] (published 2.25x), but Whisper vLLM 3.74x [3.67, 3.81] (3.50x) and Whisper CT2 beam 4 8.70x [8.57, 8.83] (7.90x): the substitute clips give Rumble and Slim Voxtral about 15 % fewer output tokens than the original clips and Whisper only about 5 % fewer, so the Whisper ratios come out 7-10 % higher. Absolute ms: Rumble 73.5 (81.2), Slim 163.5 (182.6), Whisper 274.6 (285.7), CT2 639.1 (645.0); they also depend on CPU and driver |
| serving throughput / long-audio wall time | `results/serving/like_for_like.json` (MODE=like) and `best_per_model.json` (MODE=best). Whisper and Slim Voxtral are GPU-bound at N = 256, so their peaks should land within a few % on an A6000. Rumble is CPU-bound, so its numbers follow the CPU cores you give it (6 for like-for-like, 12 for best). The published peaks moved about ±3 % between hosts; the order of the models should not change. Long-form WER within about 0.1 |

`MODE` (bench/serve_bench.sh) sets the server flags: `like` (default) = `--max-num-batched-tokens 8192` + the decode plugin
for every model; `best` = each model's best setup; `previous` = vLLM's default batch budget and no plugin, which
reproduces the first, superseded server runs in `results/raw/concurrency/`.
