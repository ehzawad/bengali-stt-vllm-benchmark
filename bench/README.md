# bench/

All scripts read their locations from `config.env` (copy `config.env.example`). One flat folder so every module imports
its neighbours.

| file | role |
|---|---|
| `asr_core.py`, `bench_run.py`, `bench_run_set.py`, `bench_score.py` | the public [bengali-asr-benchmark](https://github.com/ehzawad/bengali-asr-benchmark) harness at commit `efe7371`, code unchanged (a few comments reworded): audio path (load, downmix, 16 kHz, 25-s pieces, PCM16 staging), model backends, scorer normaliser |
| `bnnorm.py`, `views.py` | frozen normaliser; view-D collapse, loop statistics |
| `decode_accuracy.py` | accuracy decodes, batch 1, one model per process: Rumble, Voxtral, Whisper (vLLM / faster-whisper) |
| `decode_nospeech.py` | no-speech decodes for Rumble and Voxtral (Whisper: `decode_accuracy.py --nospeech`) |
| `decode_whisper_hf.py` | the 1st-place Kaggle notebook's HF transformers recipe (faithfulness check) |
| `decode_ctc.py` | accuracy decodes for CTC models (NeMo CTC, wav2vec2 CTC) through the same audio path, batch 1, greedy, CPU or GPU ([REPRODUCE.md](../REPRODUCE.md) section 7) |
| `longform_ctc.py` | audiobook decode for the same CTC models on the frozen VAD pieces (scored by `longform_score.py`) |
| `score_extra.py` | `score_accuracy.py` unchanged, plus the FLEURS groups, the added arm codes and a chosen reference arm for the paired differences |
| `export_predictions.py` | decoder output -> per-utterance files (`results/per_utterance` format) |
| `score_accuracy.py` | WER / CER, paired stratified cluster bootstrap, no-speech; `--check` against published files |
| `compare_hyps.py` | utterance-level agreement of a new decode with the published hypotheses (no references needed) |
| `latency_b1.py`, `latency_matrix.sh` | batch-1 latency harness (one engine per run) and the ABBA job driver |
| `launch_server.sh` | `vllm serve` with the benchmark flags (same for every model; `MNBT` = `--max-num-batched-tokens`, default 8192; `SF_PLUGIN=1` loads the decode plugin) |
| `plugins/sf_transcription/` | vLLM general plugin: soundfile decode on `/v1/audio/transcriptions` (Whisper, Voxtral); vLLM 0.34 otherwise retries torchcodec/FFmpeg on every request ([README](plugins/sf_transcription/README.md)) |
| `serve_bench.sh`, `loadgen.py`, `client.py` | users-at-once benchmark: server sessions in ABBA order, closed-loop load generator, streaming client; `MODE=like` (published like-for-like), `best` (each model at its best), `previous` (first, superseded release) |
| `longform_run.py`, `longform_eval.py`, `transcribe.py`, `segment.py`, `rumble_common.py`, `audio_io.py` | long-audio pipeline: decode file, Silero VAD pieces <= 25 s (frozen pieces from data/longform/pieces), streamed requests, per-piece repeat collapse, stitching |
| `longform_score.py` | book-text scoring on the frozen spans |
| `score_speed.py`, `report_xarch.py` | latency / users-at-once tables from raw runs; SUMMARY.md from XAB_SCORES.json |
| `run_local.sh` | single-GPU runner: accuracy, latency, serving, scoring, smoke |

Provenance: the published runs were produced by these scripts' originals; the clean-up made paths configurable, merged
the per-model batch-1 harnesses into `latency_b1.py` (their batch-1 path only) and the per-model accuracy drivers into
`decode_accuracy.py` (same backends, prompts, caps and loop), and removed experiment-specific options. Scoring code was
re-run after the clean-up and reproduces every published number from the shipped files (`tools/verify_published.sh`).

Server modes (`serve_bench.sh`, also `MODE=... bash run_local.sh serving`); every mode gives every model the same CPU and RAM:

| mode | models | flags beyond the shared ones |
|---|---|---|
| `like` | R16, VS16, TW | `--max-num-batched-tokens 8192`, plugin, 2 API servers, 2 load processes |
| `best` | R16 (4 API servers), VS4 (NVFP4), TW | 8192, plugin; `OMP_NUM_THREADS=1`, `VLLM_MAX_AUDIO_PREPROCESS_WORKERS=8`, 4 load processes |
| `previous` | R16, R8, VS16, VS4, TW | vLLM default budget (2048 on this GPU), no plugin |

Shared flags (`launch_server.sh`): `--gpu-memory-utilization 0.85 --max-num-seqs 256 --renderer-num-workers 4
--no-enable-prefix-caching --mm-processor-cache-gb 0 --media-io-kwargs '{"audio": {"audio_backend": "soundfile"}}'
--seed 0`, `--max-model-len` 448 (Whisper) or 2048, and the mistral format flags for Voxtral. The best-per-model host
also had FFmpeg 8.0 libraries loadable, which the plugin makes irrelevant for decoding. Other engines (TensorRT-LLM,
transformers, SGLang): [../engines/ENGINES.md](../engines/ENGINES.md).
