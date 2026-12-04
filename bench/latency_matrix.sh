#!/bin/bash
# Batch-1 latency matrix on ONE GPU: a fresh engine process per run, ABBA block order (forward, reversed, forward, ...)
# so slow drift during the job hits every model alike, a compute-process check before and after every run (another
# process on the GPU invalidates the run), and a local copy of the workload with the page cache warmed.
#   source bench/config.env
#   TAG=lat600 ARMS="R16 VS16 TW TC4" [BLOCKS=4] [WORKLOAD=$DATA_ROOT/workloads/latency600] [LIMIT=50] bash bench/latency_matrix.sh
# ARMS codes: R16 Rumble-2-Flash-bn, R8 Rumble-2-Flash-bn-FP8, VS16 Voxtral-Mini-Slim-bn, VS4 Voxtral-Mini-Slim-bn-NVFP4,
#             TW Tugstugi Whisper-medium on vLLM, TC4 the same on faster-whisper beam 4.
# Put R16 in every job: score_speed.py reports each arm as a ratio to the R16 runs of the same job.
# Output: $WORK_DIR/raw/latency/<TAG>_<GPU>/b1_<ARM>_blk<k>.json + STATUS.json (score with score_speed.py --raw $WORK_DIR/raw).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${MODEL_DIR:?}" "${VLLM_ENV:?}" "${DATA_ROOT:?}" "${WORK_DIR:?}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn GPU_UTIL=${GPU_UTIL:-0.85}
TAG=${TAG:?}; ARMS=${ARMS:?}; BLOCKS=${BLOCKS:-4}; WL=${WORKLOAD:-$DATA_ROOT/workloads/latency600}
declare -A SPEC=([R16]="rumble:$MODEL_DIR/Rumble-2-Flash-bn" [R8]="rumble:$MODEL_DIR/Rumble-2-Flash-bn-FP8"
                 [VS16]="voxtral:$MODEL_DIR/Voxtral-Mini-Slim-bn" [VS4]="voxtral:$MODEL_DIR/Voxtral-Mini-Slim-bn-NVFP4"
                 [TW]="whisper_vllm:$MODEL_DIR/tugstugi-whisper-medium"
                 [TC4]="whisper_ct2:$MODEL_DIR/tugstugi-whisper-medium-ct2-fp16+beam:4")
if [[ " $ARMS " == *" TC4 "* ]]; then
  : "${FW_ENV:?set FW_ENV for the faster-whisper arm}"
  FWSP=$("$FW_ENV/bin/python" -c "import site; print(site.getsitepackages()[0])")
  FWLD=$FWSP/nvidia/cublas/lib:$FWSP/nvidia/cudnn/lib:$FWSP/nvidia/cuda_nvrtc/lib:$FWSP/nvidia/cuda_runtime/lib
fi
NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); GK=$(echo "$NAME" | sed 's/^NVIDIA //; s/ /_/g')
n=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | grep -c .)
[ "$n" = 1 ] || { echo "exactly one visible GPU is required (CUDA_VISIBLE_DEVICES), found $n"; exit 8; }
O=$WORK_DIR/raw/latency/${TAG}_${GK}; mkdir -p "$O/logs"
say() { echo "$(date '+%F %T') $*"; }
apps_now() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ' | grep -v '^$'; }
gpucheck() { echo "$(date '+%F %T') $1 | $(nvidia-smi --query-gpu=name,memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw --format=csv,noheader | head -1) | apps: [$(apps_now | tr '\n' ' ')]" >> "$O/gpucheck.log"; }
LD=${TMPDIR:-/tmp}/bn_stt_speed_$$; mkdir -p "$LD/wav"
cp "$WL/manifest.json" "$LD/"; cp "$WL"/wav/*.wav "$LD/wav/"; cat "$LD"/wav/*.wav > /dev/null
echo "workload $(basename "$WL") manifest sha256 $(sha256sum "$LD/manifest.json" | cut -d' ' -f1)" > "$O/env_workload.txt"
export SPEED_DATA=$LD
{ nvidia-smi -L | sed 's/(UUID.*//'; lscpu | grep -E 'Model name|^CPU\(s\)'; echo "nproc=$(nproc)"
  "$VLLM_ENV/bin/python" -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
  sha256sum "$HERE/latency_b1.py" "$0"; } > "$O/env.txt" 2>&1
CCD=$WORK_DIR/cache/$GK; mkdir -p "$CCD"
export TORCHINDUCTOR_CACHE_DIR=$CCD/inductor TRITON_CACHE_DIR=$CCD/triton XDG_CACHE_HOME=$CCD/xdg VLLM_CACHE_ROOT=$CCD/vllm
gpucheck "job start"
read -ra A <<< "$ARMS"
RV=(); for ((i=${#A[@]}-1; i>=0; i--)); do RV+=("${A[$i]}"); done
NFAIL=0
for ((b=0; b<BLOCKS; b++)); do
  if (( b % 2 == 0 )); then L=("${A[@]}"); else L=("${RV[@]}"); fi
  for arm in "${L[@]}"; do
    name=b1_${arm}_blk$b
    [ -f "$O/$name.json" ] && { say "$name done already"; continue; }
    gpucheck "before $name"
    for t in $(seq 30); do [ -z "$(apps_now)" ] && break; sleep 2; done
    if [ -n "$(apps_now)" ]; then say "another process is on the GPU before $name: stopping"; echo "YIELDED before $name" >> "$O/invalid.txt"; break 2; fi
    spec=${SPEC[$arm]}
    if [ "$arm" = TC4 ]; then
      LD_LIBRARY_PATH=$FWLD:${LD_LIBRARY_PATH:-} timeout 50m "$FW_ENV/bin/python" "$HERE/latency_b1.py" --arm "$spec" --out "$O/$name.json" ${LIMIT:+--limit $LIMIT} > "$O/logs/$name.log" 2>&1
    else
      PATH=$VLLM_ENV/bin:$PATH timeout 40m "$VLLM_ENV/bin/python" "$HERE/latency_b1.py" --arm "$spec" --out "$O/$name.json" ${LIMIT:+--limit $LIMIT} > "$O/logs/$name.log" 2>&1
    fi
    rc=$?; [ $rc != 0 ] && NFAIL=$((NFAIL + 1))
    gpucheck "after $name"; sleep 3
    [ -n "$(apps_now)" ] && { echo "$name foreign_after" >> "$O/invalid.txt"; say "$name: a process is still on the GPU after the run -> invalid"; }
    say "$name rc=$rc $(grep -aE '^\[[^]]*\|b1\]' "$O/logs/$name.log" | tail -1)"
    [ $rc != 0 ] && tail -5 "$O/logs/$name.log"
  done
done
gpucheck "job end"; rm -rf "$LD"
NINV=$(grep -vc YIELDED "$O/invalid.txt" 2>/dev/null || true); NINV=${NINV:-0}
YLD=$(grep -c YIELDED "$O/invalid.txt" 2>/dev/null || true); YLD=${YLD:-0}
echo "{\"tag\": \"$TAG\", \"arms\": \"$ARMS\", \"blocks\": $BLOCKS, \"failed_runs\": $NFAIL, \"invalid_runs\": $NINV, \"yielded\": $YLD, \"gpu_util\": $GPU_UTIL, \"limit\": \"${LIMIT:-}\"}" > "$O/STATUS.json"
say "MATRIX_DONE $TAG $O; failed runs $NFAIL, invalid runs $NINV, yielded $YLD"
[ "$YLD" != 0 ] && exit 75
{ [ "$NFAIL" != 0 ] || [ "$NINV" != 0 ]; } && exit 1
exit 0
