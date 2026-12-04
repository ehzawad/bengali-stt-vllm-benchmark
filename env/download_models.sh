#!/bin/bash
# Download the benchmarked checkpoints into $MODEL_DIR and convert Whisper to CTranslate2 float16.
# The ehzawad repos are gated: accept the licence on each model page first, then export HF_TOKEN with a read token of your account.
#   source bench/config.env; bash env/download_models.sh
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)     # absolute: the hash check below runs from $MODEL_DIR
: "${MODEL_DIR:?}" "${VLLM_ENV:?}" "${FW_ENV:?}"
[ -n "${HF_TOKEN:-}" ] || { echo "export HF_TOKEN=<your read token> (gated repos)"; exit 2; }
HF=$VLLM_ENV/bin/hf
mkdir -p "$MODEL_DIR"
$HF download ehzawad/Rumble-2-Flash-bn            --revision 06b931633ae51b34c1115417bde632e5c895466f --local-dir "$MODEL_DIR/Rumble-2-Flash-bn" --exclude "fp8/*"
$HF download ehzawad/Rumble-2-Flash-bn-FP8        --revision b0c03ccd5f86eec59dd922ed19c7f9cd09adcd27 --local-dir "$MODEL_DIR/Rumble-2-Flash-bn-FP8"
$HF download ehzawad/Voxtral-Mini-Slim-bn         --revision 7c40fbfc0e7e058c89b7f210e6b6086624419593 --local-dir "$MODEL_DIR/Voxtral-Mini-Slim-bn"
$HF download ehzawad/Voxtral-Mini-Slim-bn-NVFP4   --revision f5f4625cc2e9073cd9cf528503d1232b1e7feb56 --local-dir "$MODEL_DIR/Voxtral-Mini-Slim-bn-NVFP4"
$HF download bengaliAI/tugstugi_bengaliai-asr_whisper-medium --revision da605cc1bd2f60a18d8e440e977ddfa921a88e63 \
    --local-dir "$MODEL_DIR/tugstugi-whisper-medium" --include "*.json" --include "*.txt" --include "*.safetensors"
if [ ! -f "$MODEL_DIR/tugstugi-whisper-medium-ct2-fp16/model.bin" ]; then
  "$FW_ENV/bin/ct2-transformers-converter" --model "$MODEL_DIR/tugstugi-whisper-medium" \
      --output_dir "$MODEL_DIR/tugstugi-whisper-medium-ct2-fp16" --quantization float16 \
      --copy_files tokenizer.json preprocessor_config.json
fi
# sha256 of the weight files that were benchmarked (compare: sha256sum -c env/model_sha256.txt from $MODEL_DIR)
(cd "$MODEL_DIR" && sha256sum -c "$HERE/model_sha256.txt") || echo "WARNING: a weight file differs from the benchmarked one"
