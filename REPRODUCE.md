# Reproduce

Everything runs on one Linux machine with one NVIDIA GPU, CUDA driver >= 13.0, Python 3.12, about
45 GB of disk (models 16 GB, environments 14 GB, test sets 6 GB, runs). No job scheduler is needed: every step is a
plain command.
Times are for the GPU used here (exact configuration not disclosed because of infrastructure constraints).

## 0. Verify the published numbers from the shipped files (CPU only, 1 minute)

```bash
python3 -m venv ~/venvs/score && ~/venvs/score/bin/pip install -r env/requirements-score.txt
PY=~/venvs/score/bin/python bash tools/verify_published.sh
```
Recomputes every accuracy number (WER, CER, paired bootstrap intervals, no-speech counts, Kaggle appendix) from
`results/per_utterance/`, and every batch-1 latency and users-at-once number from `results/raw/`, and compares them with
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
$P data/build/build_codemix.py             # b) SPRING-INX code-mixed (from the test-set dataset) + MUCS 2021 blind (OpenSLR 104): audio + ORIGINAL transcripts
$P data/build/build_longform.py --ytdlp ~/venvs/ytdlp/bin/yt-dlp   # c) 4 audiobooks (Commons + YouTube), 16 kHz, trim, sha256 checks
#    + the 4 book texts into $DATA_ROOT/longform/refs/ (commands in data/longform/README.md; checked by sha256)
$P data/build/build_nospeech_subset.py     # d) the 299 audiobook non-speech clips of the no-speech set (int16 sha256 checks)
$P data/build/build_workloads.py           # e) speed workloads: duration-matched public substitutes (see data/README.md)
```
Each builder prints how many frozen ids it rebuilt and whether references / audio hashes match. `build_svq.py` must
report 0 missing and 0 reference mismatches; otherwise the dataset changed upstream and the SVQ numbers are not
comparable. Code-mixed references are the original transcripts here, so those sets are compared through hypothesis
agreement, not WER (README, "Known limitations").

## 4. Smoke run (about 30 minutes, after steps 1-3)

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
- servers: one session per model, N = 1 and 16 users at once (15 s windows), and the first audiobook (65 min, 64
  pieces at once). The long-form scorer needs all 4 recordings, so the smoke run only checks that the pipeline completes.
- every smoke output goes to `$WORK_DIR/smoke/`, so the full runs below never resume (or score) the 50-clip parts.

## 5. Full runs, one command per claim

```bash
source bench/config.env
bash bench/run_local.sh accuracy          # ~2.5 h: SVQ + code-mixed + no-speech, 4 arms (QUANT=1 adds the FP8 / NVFP4 arms)
bash bench/run_local.sh score-accuracy    # SVQ WER/CER vs published (tolerance 0.5 WER), hypothesis agreement on every set
bash bench/run_local.sh latency           # ~1.5 h: 600 clips, ARMS="R16 VS16 TW TC4", 4 ABBA blocks
bash bench/run_local.sh serving           # ~1.5 h: like-for-like, R16 VS16 TW, 2 sessions each (A B C C B A), N = 1,4,16,64,256, + audiobooks
bash bench/run_local.sh score-speed       # latency, users-at-once and long-form tables from your runs
MODE=best bash bench/run_local.sh serving       # each model at its best: R16 (4 API servers), VS16, VS4, TW
MODE=best bash bench/run_local.sh score-speed   # -> $WORK_DIR/best/speed_scores.json
```
Whisper beam-4 long-audio wall time runs inside `serving` (faster-whisper in-process). The Kaggle appendix and the
additional panel need data that is not public (data/README.md); their decoders are `bench/decode_accuracy.py` and
`bench/decode_whisper_hf.py`.

## 6. What "reproduced" means here

| quantity | expected agreement with results/ |
|---|---|
| SVQ WER / CER, same GPU type | within 0.4 WER per model; differences between models keep their sign and interval |
| hypotheses (any set) | >= 92 % identical after normalisation, WER vs published text <= 1 |
| no-speech | Rumble and Slim Voxtral 0 non-empty, Whisper non-empty on every clip |
| batch-1 latency | on the original workload: ratios to Rumble within their published intervals. On the public substitute (step 3e) a clean re-run on the same GPU type gave Slim Voxtral 2.23x [2.19, 2.26] (published 2.25x), but Whisper vLLM 3.74x [3.67, 3.81] (3.50x) and Whisper CT2 beam 4 8.70x [8.57, 8.83] (7.90x): the substitute clips give Rumble and Slim Voxtral about 15 % fewer output tokens than the original clips and Whisper only about 5 % fewer, so the Whisper ratios come out 7-10 % higher. Absolute ms: Rumble 73.5 (81.2), Slim 163.5 (182.6), Whisper 274.6 (285.7), CT2 639.1 (645.0); they also depend on CPU and driver |
| serving throughput / long-audio wall time | `results/serving/like_for_like.json` (MODE=like) and `best_per_model.json` (MODE=best). Whisper and Slim Voxtral are GPU-bound at N = 256, so their peaks should land within a few % on the same GPU type. Rumble is CPU-bound, so its numbers follow the CPU you give it. The published peaks moved about ±3 % between hosts; the order of the models should not change. Long-form WER within about 0.1 |

`MODE` (bench/serve_bench.sh) sets the server flags: `like` (default) = `--max-num-batched-tokens 8192` + the decode plugin
for every model; `best` = each model's best setup; `previous` = vLLM's default batch budget and no plugin, which
reproduces the first, superseded server runs in `results/raw/users_at_once/`.

## 7. Added: two CTC models and the FLEURS Bengali test split

Two CTC models (no vLLM) and a FLEURS column, decoded through the same audio path (25-s pieces, PCM16 staging, batch 1,
greedy) and scored with the same, unchanged `bench/score_accuracy.py`.

| code | model | where from | licence |
|---|---|---|---|
| FC | FastConformer CTC | [hishab/titu_stt_bn_fastconformer](https://huggingface.co/hishab/titu_stt_bn_fastconformer) (`.nemo`) | CC BY-NC 4.0 |
| W2V | wav2vec2 CTC | Kaggle model `nischaydnk/bengali-wav2vec2-finetuned` (Hugging Face folder layout) | see its Kaggle page |

`bench/score_extra.py` also registers the arm codes `CTN` ([ehzawad/cohere-transcribe-2.0-nano-bn](https://huggingface.co/ehzawad/cohere-transcribe-2.0-nano-bn))
and `CT2` ([ehzawad/cohere-transcribe-2.0-bn](https://huggingface.co/ehzawad/cohere-transcribe-2.0-bn)) for per-utterance
files in the same format.

```bash
python3.12 -m venv ~/venvs/ctc && ~/venvs/ctc/bin/pip install -r env/requirements-ctc.txt   # NeMo 3.0.0 + transformers
source bench/config.env; C=~/venvs/ctc/bin/python
$C data/build/build_fleurs.py      # FLEURS bn_in test, 920 recordings (+ fleurs_test_nodigit.jsonl, 733); checks ids, audio sha256, references
SVQ=$(ls $DATA_ROOT/svq/svq_*.jsonl | sort | paste -sd, -)
PARTS="--part svq=$SVQ --part cm_spring=$DATA_ROOT/codemix/cm_spring.jsonl --part cm_mucs_blind=$DATA_ROOT/codemix/cm_mucs_blind.jsonl --part fleurs=$DATA_ROOT/fleurs/fleurs_test.jsonl"
cd bench
$C decode_ctc.py --kind nemo_ctc --model $MODEL_DIR/titu_stt_bn_fastconformer.nemo --out $WORK_DIR/accuracy/FC --label FC \
   $PARTS --nospeech $DATA_ROOT/nospeech/manifest.jsonl --device cpu
$C decode_ctc.py --kind wav2vec2_ctc --model $MODEL_DIR/bengali-wav2vec2-finetuned --out $WORK_DIR/accuracy/W2V --label W2V \
   $PARTS --nospeech $DATA_ROOT/nospeech/manifest.jsonl --device cpu
# the three published models on FLEURS (vLLM env, one GPU), same settings as section 5
$VLLM_ENV/bin/python decode_accuracy.py --kind rumble --model $MODEL_DIR/Rumble-2-Flash-bn --out $WORK_DIR/accuracy/R16 --label R16 --part fleurs=$DATA_ROOT/fleurs/fleurs_test.jsonl
$VLLM_ENV/bin/python decode_accuracy.py --kind voxtral --model $MODEL_DIR/Voxtral-Mini-Slim-bn --out $WORK_DIR/accuracy/VS16 --label VS16 --part fleurs=$DATA_ROOT/fleurs/fleurs_test.jsonl
$VLLM_ENV/bin/python decode_accuracy.py --kind whisper_vllm --model $MODEL_DIR/tugstugi-whisper-medium --out $WORK_DIR/accuracy/TW --label TW --part fleurs=$DATA_ROOT/fleurs/fleurs_test.jsonl
E=$WORK_DIR/per_utterance_extra
for a in FC W2V R16 VS16 TW; do for s in svq cm_spring cm_mucs_blind fleurs nospeech; do
  f=$WORK_DIR/accuracy/$a/dev_$s/predictions.json; [ -f $f ] && $SCORE_PY export_predictions.py --set $s --arm $a --pred $f --out $E
done; done
$SCORE_PY score_extra.py --dir $E --out $WORK_DIR/scores_extra.json --ref-arm R16 --make-nodigit
# audiobooks (frozen VAD pieces), scored by longform_score.py unchanged
$C longform_ctc.py --kind nemo_ctc --model $MODEL_DIR/titu_stt_bn_fastconformer.nemo --label FC --out $WORK_DIR/lf_rows_FC.json --device cpu
$C longform_ctc.py --kind wav2vec2_ctc --model $MODEL_DIR/bengali-wav2vec2-finetuned --label W2V --out $WORK_DIR/lf_rows_W2V.json --device cpu
$SCORE_PY longform_score.py --refs-dir $DATA_ROOT/longform/refs --spans ../data/longform/SPANS.json \
   --rows FC=$WORK_DIR/lf_rows_FC.json W2V=$WORK_DIR/lf_rows_W2V.json --out $WORK_DIR/lf_scores_ctc.json
```

- Both CTC models run on a CPU (`--device cpu`, fp32); `--device cuda` gives the same text up to rare float
  differences. FC's decoding strategy is `greedy_batch` (NeMo's batched greedy CTC; same text as `greedy`). The FC
  model card's own example reproduces word for word through this path.
- W2V: `processor.batch_decode` leaves `<unk>` in the text where the checkpoint's label set had no symbol (nearly every
  piece ends with one). `decode_ctc.py` turns such markers into a word boundary, the way the normaliser treats
  punctuation; `--keep-special` keeps them (then the last word of every piece counts as an error). Both texts are kept
  per piece.
- FLEURS reference = the dataset's `transcription` column (FLEURS's normalised transcript; `bnnorm` on top, as for
  every set). 187 of its 920 references write numbers as digits (mostly ASCII digits); none of the models here writes
  digits, so `score_extra.py` reports the full split and the 733-recording digit-free subset (the subset of the earlier
  bengali-asr-benchmark FLEURS table). 50 references also contain Latin-script words, which every model writes in
  Bengali script or skips. FLEURS has no speaker ids: bootstrap clusters are the 349 normalised sentences.
- Code-mixed sets: the manifests of `build_codemix.py` carry the original transcripts, so the exported counts are
  against those. For the published (transliterated) references, put the dataset's `reference` column into the
  manifest's `text` (join by id, see data/README.md) before decoding. The 1,055 public mixed-panel clips of the
  Hugging Face dataset (`mixed_panel_*` configs) decode the same way (`--part mixed_panel=...`).
- The CTC arms are not part of `run_local.sh` or `tools/verify_published.sh`; their numbers are not in `results/`.
