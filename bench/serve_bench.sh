#!/bin/bash
# Concurrency + long-audio benchmark on ONE GPU. For each model: start the vLLM 0.34 OpenAI server (launch_server.sh),
# run the closed-loop load test (loadgen.py, concurrency workload, N = LEVELS) and the long-form set (longform_run.py ->
# longform_eval.py, VAD pieces, 64 pieces in flight), stop the server. Model order is forward then reversed (REPS=2:
# A B C C B A), so drift during the job hits every model alike. Then the faster-whisper beam-4 long-form run
# (in-process, no server; CT2_LF=1).
#   source bench/config.env; OUT=dir [MODE=like|best|previous] [CONFIGS=...] [REPS=2] [LEVELS=1,4,16,64,256]
#   [DURATION=30] [WARMUP=12] [LF=1] [CT2_LF=1] [LF_LIMIT=0] bash bench/serve_bench.sh
# MODE (sets the defaults below; any knob given explicitly wins):
#   like      the published like-for-like run (images 3-5, results/serving/like_for_like.json): R16 VS16 TW, the same
#             flags for every model, MNBT=8192, SF_PLUGIN=1, 2 API servers, 2 load-generator processes. Published on
#             6 CPU cores / 16 GB RAM.
#   best      each model at its best (image 6, results/serving/best_per_model.json): R16 with 4 API servers, VS16,
#             VS4 (its NVFP4 build), TW; MNBT=8192 and SF_PLUGIN=1 for all; OMP_NUM_THREADS=1,
#             VLLM_MAX_AUDIO_PREPROCESS_WORKERS=8, 4 load-generator processes, CT2_LF=0. Published on 12 CPU cores /
#             24 GB RAM for every arm.
#   previous  the first, superseded release (results/raw/concurrency): MNBT=default (vLLM picks 2048), SF_PLUGIN=0.
# Resumable: a finished load test (has "end") or long-form file (has "summary") is skipped.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${MODEL_DIR:?}" "${VLLM_ENV:?}" "${DATA_ROOT:?}"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
OUT=${OUT:?}; mkdir -p "$OUT"
MODE=${MODE:-like}
declare -A APIS
case $MODE in
  like)     D_CONFIGS="R16 VS16 TW"; D_MNBT=8192; D_SF=1; D_PROCS=2; D_CT2=1 ;;
  best)     D_CONFIGS="R16 VS16 VS4 TW"; D_MNBT=8192; D_SF=1; D_PROCS=4; D_CT2=0; APIS[R16]=4
            export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} VLLM_MAX_AUDIO_PREPROCESS_WORKERS=${VLLM_MAX_AUDIO_PREPROCESS_WORKERS:-8} ;;
  previous) D_CONFIGS="R16 R8 VS16 VS4 TW"; D_MNBT=default; D_SF=0; D_PROCS=2; D_CT2=1 ;;
  *) echo "MODE must be like, best or previous"; exit 2 ;;
esac
CONFIGS=${CONFIGS-$D_CONFIGS}; REPS=${REPS:-2}; LEVELS=${LEVELS:-1,4,16,64,256}
DURATION=${DURATION:-30}; WARMUP=${WARMUP:-12}; LF=${LF:-1}; CT2_LF=${CT2_LF:-$D_CT2}; LF_LIMIT=${LF_LIMIT:-0}
WORKLOAD=${WORKLOAD_CONC:-$DATA_ROOT/workloads/concurrency}
LF_MANIFEST=${LF_MANIFEST:-$DATA_ROOT/longform/manifest.jsonl}
export API_SERVERS=${API_SERVERS:-2} RENDER_WORKERS=${RENDER_WORKERS:-4} GPU_UTIL=${GPU_UTIL:-0.85} MAX_SEQS=256
export MNBT=${MNBT:-$D_MNBT} SF_PLUGIN=${SF_PLUGIN:-$D_SF}
PROCS=${PROCS:-$D_PROCS}
PY=$VLLM_ENV/bin/python
GNAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); GK=$(echo "$GNAME" | sed 's/^NVIDIA //; s/ /_/g')
CCD=$OUT/cache; mkdir -p "$CCD"
export TORCHINDUCTOR_CACHE_DIR=$CCD/inductor TRITON_CACHE_DIR=$CCD/triton VLLM_CACHE_ROOT=$CCD/vllm XDG_CACHE_HOME=$CCD/xdg
declare -A MP KIND MAXLEN XTRA
MP[R16]=$MODEL_DIR/Rumble-2-Flash-bn;              KIND[R16]=rumble;  MAXLEN[R16]=2048
MP[R8]=$MODEL_DIR/Rumble-2-Flash-bn-FP8;           KIND[R8]=rumble;   MAXLEN[R8]=2048
MP[VS16]=$MODEL_DIR/Voxtral-Mini-Slim-bn;          KIND[VS16]=voxtral; MAXLEN[VS16]=2048
MP[VS4]=$MODEL_DIR/Voxtral-Mini-Slim-bn-NVFP4;     KIND[VS4]=voxtral; MAXLEN[VS4]=2048
MP[TW]=$MODEL_DIR/tugstugi-whisper-medium;         KIND[TW]=whisper;  MAXLEN[TW]=448
VSX="--tokenizer-mode mistral --config-format mistral --load-format mistral"
XTRA[R16]=""; XTRA[R8]=""; XTRA[VS16]=$VSX; XTRA[VS4]=$VSX; XTRA[TW]=""
LOG=$OUT/serve.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
{ nvidia-smi -L | sed 's/(UUID.*//'; lscpu | grep -E 'Model name|^CPU\(s\)'; echo "nproc=$(nproc)"
  $PY -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"; free -g | head -2
  sha256sum "$0" "$HERE"/loadgen.py "$HERE"/client.py "$HERE"/longform_run.py "$HERE"/launch_server.sh \
    "$HERE"/longform_eval.py "$HERE"/transcribe.py "$HERE"/rumble_common.py "$HERE"/segment.py \
    "$HERE"/plugins/sf_transcription/vllm_sf_transcription.py; } > "$OUT/env_$GK.txt" 2>&1
say "start on '$GNAME' ($GK); MODE $MODE; configs [$CONFIGS] x $REPS; levels $LEVELS; window $DURATION s after $WARMUP s; API_SERVERS $API_SERVERS (R16: ${APIS[R16]:-$API_SERVERS}) RENDER_WORKERS $RENDER_WORKERS GPU_UTIL $GPU_UTIL MNBT $MNBT SF_PLUGIN $SF_PLUGIN procs $PROCS OMP_NUM_THREADS ${OMP_NUM_THREADS:-unset} VLLM_MAX_AUDIO_PREPROCESS_WORKERS ${VLLM_MAX_AUDIO_PREPROCESS_WORKERS:-unset}"
ORDER=()
read -ra C <<< "$CONFIGS"
for ((r=1; r<=REPS; r++)); do
  if (( r % 2 == 1 )); then for c in "${C[@]}"; do ORDER+=("$c:$r"); done
  else for ((i=${#C[@]}-1; i>=0; i--)); do ORDER+=("${C[$i]}:$r"); done; fi
done
PORT=$((18000 + RANDOM % 2000))
FAILS=()
for cr in "${ORDER[@]}"; do
  name=${cr%%:*}; rep=${cr##*:}; k=${KIND[$name]}
  RJ=$OUT/load_${name}_r${rep}_$GK.json; LJ=$OUT/lf_${name}_r${rep}_$GK.json
  SL=$OUT/server_${name}_r${rep}_${GK}_$(date +%s).log
  load_done=0; lf_done=0
  [ -f "$RJ" ] && $PY -c "import json,sys; sys.exit(0 if 'end' in json.load(open('$RJ')) else 1)" 2>/dev/null && load_done=1
  { [ "$LF" = 0 ] || { [ -f "$LJ" ] && grep -q '"summary"' "$LJ"; }; } && lf_done=1
  if [ $load_done = 1 ] && [ $lf_done = 1 ]; then say "$name r$rep done already, skip"; continue; fi
  say "$name r$rep: $k ${MP[$name]} max_len ${MAXLEN[$name]} api ${APIS[$name]:-$API_SERVERS} extra [${XTRA[$name]}]"
  API_SERVERS=${APIS[$name]:-$API_SERVERS} MAX_LEN=${MAXLEN[$name]} EXTRA="${XTRA[$name]}" \
    setsid bash "$HERE/launch_server.sh" "${MP[$name]}" $PORT > "$SL" 2>&1 &
  SP=$!
  ok=0
  for i in $(seq 1 900); do
    kill -0 $SP 2>/dev/null || { say "$name r$rep: server exited"; FAILS+=("$name:r$rep:server_exit"); break; }
    curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { ok=1; break; }
    sleep 1
  done
  if [ $ok = 1 ]; then
    say "$name r$rep: healthy after ${i}s; $(grep -aoE 'Model loading took [0-9.]+ GiB|Available KV cache memory: [0-9.]+ GiB|GPU KV cache size: [0-9,]+ tokens' "$SL" | sort -u | tr '\n' ';')"
    if [ $load_done = 0 ]; then
      $PY -s "$HERE/loadgen.py" --server http://127.0.0.1:$PORT --kind $k --data "$WORKLOAD" --levels $LEVELS \
          --duration $DURATION --warmup $WARMUP --procs $PROCS --tpw 1.313 --server-pid $SP --label "$name r$rep $GNAME" \
          --server-log "$SL" --out "$RJ" ${LIMIT:+--limit $LIMIT} >> "$LOG" 2>&1
      rc=$?; say "$name r$rep: loadgen rc=$rc"; [ $rc = 0 ] || FAILS+=("$name:r$rep:load_rc$rc")
    fi
    if [ $lf_done = 0 ]; then
      $PY -s "$HERE/longform_run.py" --kind $k -- --manifest "$LF_MANIFEST" --server http://127.0.0.1:$PORT --out "$LJ" \
          --chunkers vad --sets real --concurrency 64 --tpw 1.313 --limit $LF_LIMIT --label "$name r$rep $GK" > "$LJ.log" 2>&1
      rc=$?; say "$name r$rep: longform rc=$rc"; [ $rc = 0 ] || FAILS+=("$name:r$rep:longform_rc$rc")
    fi
  else
    FAILS+=("$name:r$rep:not_healthy")
  fi
  kill -INT -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null; wait $SP 2>/dev/null
  PORT=$((PORT + 1))
done
if [ "$CT2_LF" = 1 ] && [ "$LF" = 1 ]; then
  : "${FW_ENV:?set FW_ENV (faster-whisper env) or CT2_LF=0}"
  LJ=$OUT/lf_TC4_r1_$GK.json
  if [ -f "$LJ" ] && grep -q '"summary"' "$LJ"; then say "TC4 longform done already"; else
    SPK=$("$FW_ENV/bin/python" -c "import site; print(site.getsitepackages()[0])")
    say "TC4 longform (faster-whisper beam 4, in-process, sequential pieces)"
    LD_LIBRARY_PATH=$SPK/nvidia/cublas/lib:$SPK/nvidia/cudnn/lib:$SPK/nvidia/cuda_nvrtc/lib:$SPK/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-} \
      "$FW_ENV/bin/python" -s "$HERE/longform_run.py" --kind ct2 --model "$MODEL_DIR/tugstugi-whisper-medium-ct2-fp16" --beam 4 -- \
      --manifest "$LF_MANIFEST" --server http://127.0.0.1:1 --out "$LJ" --chunkers vad --sets real --concurrency 1 \
      --limit $LF_LIMIT --label "TC4 r1 $GK" > "$LJ.log" 2>&1
    rc=$?; say "TC4 longform rc=$rc"; [ $rc = 0 ] || FAILS+=("TC4:r1:longform_rc$rc")
  fi
fi
printf '%s\n' "${FAILS[@]}" | $PY -c "import json,sys,time; f=[l.strip() for l in sys.stdin if l.strip()]; json.dump({'time': time.strftime('%F %T'), 'mode': '$MODE', 'configs': '$CONFIGS', 'reps': $REPS, 'mnbt': '$MNBT', 'sf_plugin': '$SF_PLUGIN', 'failures': f}, open('$OUT/STATUS.json', 'w'), indent=1)"
say "all done; failures: ${#FAILS[@]} ${FAILS[*]}"
[ ${#FAILS[@]} = 0 ] || exit 1
