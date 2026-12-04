#!/bin/bash
# OpenAI-compatible vLLM 0.34 server for one model of the benchmark (same flags for every model; model-format flags
# only where the format needs them).
#   launch_server.sh MODEL_DIR PORT
# Knobs (env):
#   VLLM_ENV               virtualenv with vLLM 0.34.0 (required)
#   MAX_LEN=2048           --max-model-len (448 for Whisper; set by serve_bench.sh)
#   MAX_SEQS=256           --max-num-seqs
#   GPU_UTIL=0.85          --gpu-memory-utilization
#   MNBT=8192              --max-num-batched-tokens, set EXPLICITLY and identically for every model (the published
#                          value). vLLM 0.34 picks 2048 on a 48 GB card when it is left unset, and that number is also
#                          its encoder budget, so the Whisper engine could start only one 1,500-token clip per step.
#                          MNBT=default omits the flag: that is how the first, superseded server runs in
#                          results/raw/concurrency were produced.
#   SF_PLUGIN=1            load the soundfile-decode plugin (plugins/sf_transcription, a vLLM general plugin, put on
#                          PYTHONPATH): vLLM 0.34's /v1/audio/transcriptions endpoint (Whisper, Voxtral) otherwise retries
#                          torchcodec/FFmpeg on every request before falling back to soundfile (~53 ms CPU per request vs
#                          0.7 ms; identical waveforms). Loaded for every model in the published runs; Rumble (chat
#                          endpoint) never reaches that code. SF_PLUGIN=0 reproduces the first, superseded server runs.
#   RENDER_WORKERS=4       --renderer-num-workers (audio decode + log-mel of concurrent requests in parallel)
#   API_SERVERS=2          --api-server-count
#   KV=auto                --kv-cache-dtype
#   EXTRA="..."            extra flags, e.g. the mistral format flags for Voxtral (serve_bench.sh sets them)
# Prefix caching and the multimodal processor cache are OFF (a benchmark must not let repeated clips hit a cache).
# Audio decode on the server is pinned to soundfile (--media-io-kwargs for the chat path, the plugin for the
# transcription path); clients send 16 kHz PCM16 WAV.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
MP=${1:?model dir}; PORT=${2:-8000}
VE=${VLLM_ENV:?set VLLM_ENV to the vLLM 0.34 virtualenv (see env/)}
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
if [ "${SF_PLUGIN:-1}" = 1 ]; then export PYTHONPATH=$HERE/plugins/sf_transcription${PYTHONPATH:+:$PYTHONPATH}; fi
export PATH=$VE/bin:$PATH                     # ninja for FlashInfer JIT kernels (newer GPUs need GCC >= 14)
ARGS=(serve "$MP" --served-model-name rumble --host 127.0.0.1 --port "$PORT"
      --gpu-memory-utilization "${GPU_UTIL:-0.85}" --max-model-len "${MAX_LEN:-2048}" --max-num-seqs "${MAX_SEQS:-256}"
      --limit-mm-per-prompt '{"audio": 1}' --seed 0 --no-enable-prefix-caching --mm-processor-cache-gb 0
      --media-io-kwargs '{"audio": {"audio_backend": "soundfile"}}' --disable-uvicorn-access-log
      --kv-cache-dtype "${KV:-auto}" --renderer-num-workers "${RENDER_WORKERS:-4}" --api-server-count "${API_SERVERS:-2}")
if [ "${MNBT:-8192}" != default ]; then ARGS+=(--max-num-batched-tokens "${MNBT:-8192}"); fi
echo "$(date '+%F %T') vllm ${ARGS[*]} ${EXTRA:-} (SF_PLUGIN=${SF_PLUGIN:-1})" >&2
exec "$VE/bin/vllm" "${ARGS[@]}" ${EXTRA:-}
