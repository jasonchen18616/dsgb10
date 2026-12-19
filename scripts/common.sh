#!/usr/bin/env bash
# Shared helpers for start.sh, start-switchless.sh, stop.sh, status.sh, and scripts/prepare-weights.sh.

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ENGINE_DIR="$ROOT_DIR/ds41f-4xgx10-switchless"
SERVICE_SH="$ENGINE_DIR/engine/server/service.sh"

log()  { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
warn() { printf '[%s] [WARN %s] %s\n' "$(date '+%F %T')" "$1" "${*:2}" >&2; }
fail() { printf '[%s] [%s] %s\n' "$(date '+%F %T')" "$1" "${*:2}" >&2; exit 1; }

# Load scripts/local.sh first (if present) without clobbering already-exported env vars,
# then fill in defaults from scripts/config.sh.
load_config() {
  local saved_vars=(
    WORKER WORKER2 WORKER3 FABRIC_MODE NEXT_DEV0 NEXT_DEV1 PREV_DEV0 PREV_DEV1 GID_INDEX
    DERISKED HF_REPO HF_REVISION MODEL_NAME CHECKPOINT_DIR WEIGHTS_SUBDIR FLEET_FILE
    PORT API_KEY_FILE LISTEN_ADDRS MAX_CTX SLOTS BIG_SLOTS ENCODING PREDICTION THINKING
    TABLE_SESSIONS TABLE_TOKENS VISION VISION_PORT VISION_MAX_IMAGES VISION_MAX_ROWS VISION_PYTHON
    DSGB10_VISION_WEIGHTS DSGB10_VISION_SP4 DSGB10_VISION_CACHE_DIR DSGB10_SSE_PACE_MS
    SESSION_MARGIN_GIB PREFILL_ROWS RING_CAP_BYTES WEAVE_ROWS WEAVE_MS
    DSGB10_PF_LONG_ROWS DSGB10_PF_LONG_STEPS DSGB10_PF_LONG_TARGET_US
    DSGB10_VISION_RING DSGB10_VISION_QUEUE_LAYERS DSGB10_COPY_RESUME
    OEA END_EARLY COPY_DRAFTS GSAMPLE GCOUPLE CF_MLP_FILE ENGINE_EXTRA_ARGS FRONT_EXTRA_ARGS
    DRY_RUN REBUILD AUTO_DOWNLOAD FORCE_PREPARE SKIP_SMOKE LOG_KEEP LOG_ARCHIVE_DIR
  )
  local -A exported=()
  local v
  for v in "${saved_vars[@]}"; do
    if [[ "${!v+x}" == x ]]; then
      exported[$v]="${!v}"
    fi
  done

  if [[ -f "$ROOT_DIR/scripts/local.sh" ]]; then
    # shellcheck source=/dev/null
    source "$ROOT_DIR/scripts/local.sh"
  fi
  for v in "${!exported[@]}"; do
    printf -v "$v" '%s' "${exported[$v]}"
  done

  # shellcheck source=scripts/config.sh
  source "$ROOT_DIR/scripts/config.sh"
}

workers() {
  printf '%s\n' "$WORKER" "$WORKER2" "$WORKER3"
}

all_ranks_ssh() {
  # Prints "0 local", "1 $WORKER", "2 $WORKER2", "3 $WORKER3"
  printf '0 local\n1 %s\n2 %s\n3 %s\n' "$WORKER" "$WORKER2" "$WORKER3"
}

run_on_rank() {
  local r="$1" host="$2"
  shift 2
  if [[ "$r" == 0 ]]; then
    bash -c "$*" </dev/null
  else
    ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$host" "$*"
  fi
}

acquire_lifecycle_lock() {
  if [[ "${DSGB10_LOCK_HELD:-0}" == 1 ]]; then
    return 0
  fi
  mkdir -p "$HOME/dsgb10"
  exec 9>"$HOME/dsgb10/lifecycle.lock"
  flock -n 9 || fail E_LOCK "Another start/stop/prepare operation is already in progress ($HOME/dsgb10/lifecycle.lock)."
  export DSGB10_LOCK_HELD=1
}

check_fleet_consistency() {
  [[ -f "$FLEET_FILE" ]] \
    || fail E_CONFIG "Fleet file not found: $FLEET_FILE (copy ds41f-4xgx10-switchless/fleet/homelab.conf or set FLEET_FILE in scripts/local.sh)."
  local w_arr=("$WORKER" "$WORKER2" "$WORKER3")
  local r expected got
  for r in 1 2 3; do
    expected="${w_arr[$((r - 1))]}"
    got=$(awk -F= -v k="RANK${r}_SSH" '$1==k {print $2; exit}' "$FLEET_FILE")
    [[ -n "$got" ]] || fail E_CONFIG "$FLEET_FILE is missing RANK${r}_SSH."
    [[ "$got" == "$expected" ]] \
      || fail E_CONFIG "Fleet mismatch: $FLEET_FILE has RANK${r}_SSH=$got but WORKER config has $expected."
  done
  for r in 0 1 2 3; do
    got=$(awk -F= -v k="RANK${r}_WEIGHTS" '$1==k {print $2; exit}' "$FLEET_FILE")
    [[ -n "$got" ]] || fail E_CONFIG "$FLEET_FILE is missing RANK${r}_WEIGHTS."
  done
}

resolve_fleet_file() {
  local need_rewrite=0 r got
  for r in 0 1 2 3; do
    got=$(awk -F= -v k="RANK${r}_WEIGHTS" '$1==k {print $2; exit}' "$FLEET_FILE")
    if [[ "$got" != *"/$WEIGHTS_SUBDIR/"* ]]; then
      need_rewrite=1
      break
    fi
  done
  if [[ "$need_rewrite" == 0 ]]; then
    printf '%s\n' "$FLEET_FILE"
    return
  fi
  local out="$HOME/dsgb10/service/fleet.${WEIGHTS_SUBDIR}.conf"
  if [[ "$DRY_RUN" != 1 ]]; then
    mkdir -p "$(dirname "$out")"
    awk -F= -v sub_dir="$WEIGHTS_SUBDIR" '
      /^RANK[0-3]_WEIGHTS=/ {
        r = substr($1, 5, 1)
        printf "RANK%s_WEIGHTS=~/dsgb10/weights/%s/rank%s.dsw\n", r, sub_dir, r
        next
      }
      /^RANK[0-3]_HASHMAP=/ {
        r = substr($1, 5, 1)
        printf "RANK%s_HASHMAP=~/dsgb10/engram/%s/engram_hashmap.bin\n", r, sub_dir
        next
      }
      /^RANK[0-3]_ENGRAM=/ {
        r = substr($1, 5, 1)
        printf "RANK%s_ENGRAM=~/dsgb10/engram/%s\n", r, sub_dir
        next
      }
      { print }
    ' "$FLEET_FILE" > "${out}.tmp"
    mv -f "${out}.tmp" "$out"
  fi
  printf '%s\n' "$out"
}

is_private_ipv4() {
  local ip="$1"
  [[ "$ip" == 10.* || "$ip" == 192.168.* ]] && return 0
  # RFC1918 172.16.0.0/12 (excluding docker0 172.17.0.1)
  if [[ "$ip" =~ ^172\.([0-9]+)\. ]]; then
    local o="${BASH_REMATCH[1]}"
    (( o >= 16 && o <= 31 && o != 17 )) && return 0
  fi
  # CGNAT / Tailscale 100.64.0.0/10
  if [[ "$ip" =~ ^100\.([0-9]+)\. ]]; then
    local o="${BASH_REMATCH[1]}"
    (( o >= 64 && o <= 127 )) && return 0
  fi
  return 1
}

detect_listen_addrs() {
  if [[ "$LISTEN_ADDRS" != auto ]]; then
    printf '%s\n' "$LISTEN_ADDRS"
    return
  fi
  local addrs=(127.0.0.1)
  local ip
  while read -r ip; do
    [[ -n "$ip" ]] || continue
    is_private_ipv4 "$ip" || continue
    addrs+=("$ip")
  done < <(ip -4 -o addr show scope global | awk '{split($4,a,"/"); print a[1]}' | awk '!seen[$0]++')
  printf '%s\n' "${addrs[*]}"
}

primary_lan_addr() {
  local a
  for a in $(detect_listen_addrs); do
    [[ "$a" == 127.0.0.1 ]] && continue
    printf '%s\n' "$a"
    return
  done
  printf '127.0.0.1\n'
}

ensure_built() {
  local eng_bin="$ENGINE_DIR/engine/build/server/dsgb10_rank"
  local front_bin="$ENGINE_DIR/frontend/target/release/dsfront"
  local need_eng=0 need_front=0
  if [[ "$REBUILD" == 1 || ! -x "$eng_bin" ]]; then
    need_eng=1
  elif [[ -n "$(find "$ENGINE_DIR/engine" -maxdepth 3 -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' -o -name 'CMakeLists.txt' \) -newer "$eng_bin" -print -quit 2>/dev/null)" ]]; then
    need_eng=1
  fi
  if [[ "$REBUILD" == 1 || ! -x "$front_bin" ]]; then
    need_front=1
  elif [[ -n "$(find "$ENGINE_DIR/frontend/src" "$ENGINE_DIR/frontend/Cargo.toml" -type f -newer "$front_bin" -print -quit 2>/dev/null)" ]]; then
    need_front=1
  fi
  if [[ "$need_eng" == 1 ]]; then
    log "Building C++/CUDA engine (sm_121a)..."
    (cd "$ENGINE_DIR" && cmake -S engine -B engine/build && cmake --build engine/build -j4)
  fi
  if [[ "$need_front" == 1 ]]; then
    log "Building Rust frontend (dsfront)..."
    (cd "$ENGINE_DIR/frontend" && cargo build --release -j4)
  fi
}

ensure_cfmlp() {
  local src="$ENGINE_DIR/tools/stack4/cfmlp_cml.bin"
  [[ -f "$src" ]] || fail E_CONFIG "Missing confidence-gate weights: $src"
  local want_sha
  want_sha=$(sha256sum "$src" | awk '{print $1}')
  local r host
  while read -r r host; do
    if [[ "$r" == 0 ]]; then
      local local_dst="${CF_MLP_FILE/#\~/$HOME}"
      local got_sha=""
      [[ -f "$local_dst" ]] && got_sha=$(sha256sum "$local_dst" | awk '{print $1}')
      if [[ "$got_sha" != "$want_sha" ]]; then
        cp -f "$src" "${local_dst}.tmp" && mv -f "${local_dst}.tmp" "$local_dst"
      fi
    else
      local got_sha
      got_sha=$(ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$host" "sha256sum $CF_MLP_FILE 2>/dev/null | awk '{print \$1}'" || true)
      if [[ "$got_sha" != "$want_sha" ]]; then
        scp -q -o BatchMode=yes "$src" "$host:${CF_MLP_FILE}.tmp"
        ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$host" "mv -f ${CF_MLP_FILE}.tmp $CF_MLP_FILE"
      fi
    fi
  done < <(all_ranks_ssh)
}

# Returns 0 if rank r has a valid revision-bound manifest and matching file sizes.
rank_manifest_ok() {
  local r="$1" host="$2"
  run_on_rank "$r" "$host" "
    mf=~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.manifest
    test -f \"\$mf\" || exit 1
    . \"\$mf\"
    test \"\$REPO\" = '$HF_REPO' &&
    test \"\$REVISION\" = '$HF_REVISION' &&
    test \"\$(stat -c %s ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.dsw 2>/dev/null)\" = \"\$DSW_BYTES\" &&
    test \"\$(stat -c %s ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram-l1-r${r}of4.bin 2>/dev/null)\" = \"\$E1_BYTES\" &&
    test \"\$(stat -c %s ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram-l14-r${r}of4.bin 2>/dev/null)\" = \"\$E14_BYTES\" &&
    test \"\$(stat -c %s ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram_hashmap.bin 2>/dev/null)\" = \"\$HM_BYTES\"
  " 2>/dev/null
}

# Returns 0 if all 4 ranks have valid manifests matching HF_REPO + HF_REVISION and tokenizer exists.
weights_ready() {
  [[ -f "$CHECKPOINT_DIR/tokenizer.json" ]] || return 1
  local r host
  while read -r r host; do
    rank_manifest_ok "$r" "$host" || return 1
  done < <(all_ranks_ssh)
  return 0
}

ensure_weights() {
  if [[ "$FORCE_PREPARE" != 1 ]] && weights_ready; then
    return 0
  fi
  if [[ "$AUTO_DOWNLOAD" != 1 ]]; then
    fail E_WEIGHTS "Missing DeepSeek-V4.1-Flash-1214 weights or converted rank files (AUTO_DOWNLOAD=0). Run ./scripts/prepare-weights.sh first."
  fi
  if pgrep -x dsgb10_rank >/dev/null 2>&1; then
    fail E_BUSY "Refusing to run GPU weight conversion while dsgb10_rank is live. Run ./stop.sh first."
  fi
  log "Weights or rank files missing on one or more Sparks — running automatic download, conversion, and distribution for $HF_REPO @ $HF_REVISION..."
  DERISKED="$DERISKED" \
    HF_REPO="$HF_REPO" \
    HF_REVISION="$HF_REVISION" \
    CHECKPOINT_DIR="$CHECKPOINT_DIR" \
    WEIGHTS_SUBDIR="$WEIGHTS_SUBDIR" \
    "$ROOT_DIR/scripts/prepare-weights.sh"
}

detect_vision_python() {
  if [[ "$VISION_PYTHON" != auto ]]; then
    [[ -x "$VISION_PYTHON" ]] || fail E_DEPS "VISION_PYTHON=$VISION_PYTHON is not executable."
    printf '%s\n' "$VISION_PYTHON"
    return
  fi
  local py fallback=""
  for py in "$HOME"/venvs/*/bin/python /usr/bin/python3 "$HOME"/exlr8-venv/bin/python "$HOME"/ablit-venv/bin/python; do
    [[ -x "$py" ]] || continue
    if "$py" -c "import av, torch, PIL, safetensors; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      printf '%s\n' "$py"
      return
    fi
    if [[ -z "$fallback" ]] && "$py" -c "import torch, PIL, safetensors; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      fallback="$py"
    fi
  done
  if [[ -n "$fallback" ]]; then
    log "WARNING: $fallback has no PyAV ('av'); images will work but video requires 'pip install av'." >&2
    printf '%s\n' "$fallback"
    return
  fi
  fail E_DEPS "VISION=1 requires a Python with CUDA PyTorch, Pillow, safetensors, and PyAV (set VISION_PYTHON=/path/to/python or VISION=0)."
}

start_vision_encoder() {
  [[ "$VISION" == 1 ]] || return 0
  local vpy
  vpy=$(detect_vision_python)
  local vscript="$ENGINE_DIR/tools/vision/vision_encoder.py"
  [[ -f "$vscript" ]] || fail E_CONFIG "Missing vision encoder script: $vscript"
  local vdir="$HOME/dsgb10/service/run"
  local vlog="$HOME/dsgb10/service/logs/vision.log"
  mkdir -p "$vdir" "$(dirname "$vlog")"
  stop_vision_encoder || true
  log "Starting vision/video side-encoder on 127.0.0.1:${VISION_PORT} (max_images=${VISION_MAX_IMAGES}, max_rows=${VISION_MAX_ROWS})..."
  setsid nohup "$vpy" "$vscript" \
    --model "$CHECKPOINT_DIR" \
    --host 127.0.0.1 \
    --port "$VISION_PORT" \
    --max-images "$VISION_MAX_IMAGES" \
    --max-rows "$VISION_MAX_ROWS" \
    > "$vlog" 2>&1 < /dev/null 9>&- &
  local vpid=$!
  echo "$vpid" > "$vdir/vision.pid"
  local i
  for ((i = 0; i < 60; i++)); do
    kill -0 "$vpid" 2>/dev/null || { tail -n 20 "$vlog" >&2; fail E_VISION "Vision encoder exited early (see $vlog)."; }
    if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', int('$VISION_PORT')), 1); s.close()" 2>/dev/null; then
      log "Vision/video encoder ready (pid $vpid, 127.0.0.1:${VISION_PORT})."
      return 0
    fi
    sleep 1
  done
  tail -n 20 "$vlog" >&2
  fail E_VISION "Vision encoder did not listen on 127.0.0.1:${VISION_PORT} within 60 s (see $vlog)."
}

stop_vision_encoder() {
  local pidf="$HOME/dsgb10/service/run/vision.pid"
  local pid=""
  [[ -f "$pidf" ]] && pid=$(cat "$pidf" 2>/dev/null || true)
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    local i
    for ((i = 0; i < 20; i++)); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.25
    done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$pidf"
}

check_cluster_preflight() {
  local r host
  while read -r r host; do
    local info
    info=$(run_on_rank "$r" "$host" '
      h=$(hostname -s)
      kho=$(grep -o "kho=off" /proc/cmdline || echo "MISSING")
      w=$(test -f ~/dsgb10/weights/'"$WEIGHTS_SUBDIR"'/rank'"$r"'.dsw && echo ok || echo MISSING)
      e1=$(test -f ~/dsgb10/engram/'"$WEIGHTS_SUBDIR"'/engram-l1-r'"$r"'of4.bin && echo ok || echo MISSING)
      e14=$(test -f ~/dsgb10/engram/'"$WEIGHTS_SUBDIR"'/engram-l14-r'"$r"'of4.bin && echo ok || echo MISSING)
      hm=$(test -f ~/dsgb10/engram/'"$WEIGHTS_SUBDIR"'/engram_hashmap.bin && echo ok || echo MISSING)
      printf "%s kho=%s weights=%s engram=%s/%s hashmap=%s\n" "$h" "$kho" "$w" "$e1" "$e14" "$hm"
    ') || fail E_SSH "Cannot reach rank $r ($host) over passwordless SSH."
    log "Rank $r ($host): $info"
    if [[ "$info" == *"kho=MISSING"* ]]; then
      local kr
      kr=$(run_on_rank "$r" "$host" 'uname -r' 2>/dev/null || true)
      if [[ "$kr" == 7.0.0-1019-nvidia* ]]; then
        fail E_KHO "Rank $r ($host) is missing kho=off in /proc/cmdline."
      else
        log "NOTE: rank $r ($host) kernel $kr has no kho=off in cmdline; the ibv_reg_mr ENOMEM issue is on 7.0.0-1019-nvidia, and ibv_reg_mr was tested OK on 6.17 here."
        info="${info/kho=MISSING/kho=not-needed-on-6.17}"
      fi
    fi
    if [[ "$info" == *"MISSING"* ]]; then
      fail E_WEIGHTS "Rank $r ($host) is missing converted weights or Engram shards ($info). Run ./scripts/prepare-weights.sh first."
    fi
  done < <(all_ranks_ssh)
}

build_service_env() {
  local addrs
  addrs=$(detect_listen_addrs)

  local eargs="--max-ctx $MAX_CTX --slots $SLOTS --big-slots $BIG_SLOTS"
  # Rank arguments are also transported by SSH. Refuse shell metacharacters in the new options.
  local knob
  for knob in PREFILL_ROWS RING_CAP_BYTES WEAVE_ROWS WEAVE_MS DSGB10_SSE_PACE_MS; do
    [[ ${!knob} =~ ^[0-9]+$ ]] || fail E_CONFIG "$knob must be a non-negative integer"
  done
  [[ $SESSION_MARGIN_GIB =~ ^[0-9]+([.][0-9]+)?$ ]] || fail E_CONFIG 'bad SESSION_MARGIN_GIB'
  eargs+=" --prefill-rows $PREFILL_ROWS --ring-cap $RING_CAP_BYTES --session-margin-gib $SESSION_MARGIN_GIB"
  eargs+=" --weave-rows $WEAVE_ROWS --weave-ms $WEAVE_MS"
  [[ $DSGB10_VISION_SP4 =~ ^[012]$ ]] || fail E_CONFIG 'DSGB10_VISION_SP4 requires 0, 1 or 2'
  [[ $DSGB10_VISION_SP4 == 0 || -n $DSGB10_VISION_WEIGHTS ]] || fail E_CONFIG 'SP4 requires native vision weights on every rank'
  eargs+=" --setenv DSGB10_VISION_SP4=$DSGB10_VISION_SP4"
  for knob in DSGB10_PF_LONG_ROWS DSGB10_PF_LONG_STEPS DSGB10_PF_LONG_TARGET_US \
              DSGB10_VISION_RING DSGB10_VISION_QUEUE_LAYERS DSGB10_COPY_RESUME; do
    [[ ${!knob} =~ ^[0-9]{1,7}$ ]] || fail E_CONFIG "$knob must be a non-negative integer"
    eargs+=" --setenv $knob=${!knob}"
  done
  (( 10#$DSGB10_PF_LONG_ROWS <= 12288 && 10#$DSGB10_PF_LONG_STEPS >= 1 && 10#$DSGB10_PF_LONG_STEPS <= 4 &&
     10#$DSGB10_PF_LONG_TARGET_US >= 60000 && 10#$DSGB10_PF_LONG_TARGET_US <= 500000 &&
     10#$DSGB10_VISION_RING <= 2 && 10#$DSGB10_VISION_QUEUE_LAYERS <= 32 && 10#$DSGB10_COPY_RESUME <= 1 )) ||
    fail E_CONFIG 'Out-of-range long prefill, vision queue/ring or copy resume settings'
  for knob in DSGB10_VISION_WEIGHTS DSGB10_VISION_CACHE_DIR; do
    [[ -n ${!knob} ]] || continue
    [[ ${!knob} =~ ^/[a-zA-Z0-9_.+/-]+$ ]] || fail E_CONFIG "$knob requires an absolute path without spaces or shell metacharacters"
    eargs+=" --setenv $knob=${!knob}"
  done
  export DSGB10_SSE_PACE_MS
  eargs+=" --setenv DSGB10_BUDGET=1"
  if [[ "$OEA" != off && -n "$OEA" ]]; then
    eargs+=" --setenv DSGB10_OEA=$OEA"
  else
    unset DSGB10_OEA || true
  fi
  if [[ "$END_EARLY" == 1 ]]; then
    eargs+=" --setenv DSGB10_END_EARLY=1"
  else
    unset DSGB10_END_EARLY || true
  fi
  eargs+=" --setenv DSGB10_DRAFT1=4 --setenv DSGB10_WIDE=64 --setenv DSGB10_WIDE_COST=24,2.2,57,1.1"
  eargs+=" --draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1"
  eargs+=" --setenv DSGB10_CF_MLP=$CF_MLP_FILE --setenv DSGB10_CF_ALPHA=1.0"
  eargs+=" --setenv DSGB10_CERT=1 --setenv DSGB10_CERT_DELTA=8.5"
  if [[ "$FABRIC_MODE" == switch ]]; then
    eargs+=" --setenv DSGB10_RING_DIRECT=2 --setenv DSGB10_RING_RSBAL=1"
  else
    unset DSGB10_RING_DIRECT DSGB10_RING_RSBAL || true
  fi
  eargs+=" --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2"
  eargs+=" --setenv DSGB10_L2PF=d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60"
  eargs+=" --setenv DSGB10_PF_TUNE=hc,small,down=2560"
  eargs+=" --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_DYN=5 --setenv DSGB10_DRAFT_MAXB=5"
  eargs+=" --setenv DSGB10_TOP2=1.5,0.2,1.3,1.1,0.05,3.5"
  eargs+=" --setenv DSGB10_REUSE_EXACT=1 --setenv DSGB10_HEADG=2 --setenv DSGB10_GATE_SEP=1"
  if [[ "$GSAMPLE" != 0 ]]; then
    eargs+=" --setenv DSGB10_GSAMPLE=$GSAMPLE --setenv DSGB10_GCOUPLE=$GCOUPLE"
  fi
  if [[ "$COPY_DRAFTS" == 1 ]]; then
    eargs+=" --setenv DSGB10_COPY=1 --setenv DSGB10_COPY_LOG=1 --setenv DSGB10_COPY_ENTER=32"
    eargs+=" --setenv DSGB10_COPY_SHARED=0 --setenv DSGB10_COPY_ROWS=64"
    eargs+=" --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 --setenv DSGB10_BATCH_EXACT=1"
    eargs+=" --setenv DSGB10_EXACT_SOLO=136 --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1"
  fi
  [[ -z "$ENGINE_EXTRA_ARGS" ]] || eargs+=" $ENGINE_EXTRA_ARGS"

  local fargs="--tokenizer $CHECKPOINT_DIR/tokenizer.json --encoding $ENCODING --model-name $MODEL_NAME"
  fargs+=" --table-sessions $TABLE_SESSIONS --table-tokens $TABLE_TOKENS"
  if [[ "$VISION" == 1 ]]; then
    fargs+=" --vision-addr 127.0.0.1:$VISION_PORT --max-image-rows $VISION_MAX_ROWS"
  fi
  [[ "$PREDICTION" != 1 ]] || fargs+=" --prediction"
  [[ "$THINKING" != 1 ]] || fargs+=" --thinking"
  [[ -z "$FRONT_EXTRA_ARGS" ]] || fargs+=" $FRONT_EXTRA_ARGS"

  local resolved_fleet
  resolved_fleet=$(resolve_fleet_file)
  export FLEET="$resolved_fleet"
  export DSGB10_ADDR="$addrs"
  export DSGB10_PORT="$PORT"
  [[ "$PORT" != 8888 ]] || export DSGB10_PROD=1
  export DSGB10_KEY_FILE="$API_KEY_FILE"
  export DSGB10_ENGINE_ARGS="$eargs"
  export DSGB10_FRONT_ARGS="$fargs"
}

run_smoke_test() {
  local host
  host=$(primary_lan_addr)
  local base="http://${host}:${PORT}"
  local auth_args=()
  if [[ "$API_KEY_FILE" != none ]]; then
    auth_args=(-H "Authorization: Bearer $(cat "$API_KEY_FILE")")
  fi

  log "Running smoke test against $base ..."
  curl -fsS --max-time 10 "$base/health" >/dev/null || fail E_SMOKE "/health failed on $base"

  local models
  models=$(curl -fsS --max-time 10 "${auth_args[@]}" "$base/v1/models") || fail E_SMOKE "/v1/models failed"
  [[ "$models" == *"$MODEL_NAME"* ]] || fail E_SMOKE "/v1/models missing $MODEL_NAME: $models"

  local oai
  oai=$(curl -fsS --max-time 30 "${auth_args[@]}" "$base/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with one word: pong\"}],\"max_tokens\":16,\"temperature\":0}") \
    || fail E_SMOKE "OpenAI /v1/chat/completions failed"
  [[ "${oai,,}" == *"pong"* ]] || fail E_SMOKE "OpenAI reply did not contain 'pong': $oai"

  local ant_auth=()
  if [[ "$API_KEY_FILE" != none ]]; then
    ant_auth=(-H "x-api-key: $(cat "$API_KEY_FILE")")
  fi
  local ant
  ant=$(curl -fsS --max-time 30 "${ant_auth[@]}" "$base/v1/messages" \
    -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" \
    -d "{\"model\":\"$MODEL_NAME\",\"max_tokens\":16,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Reply with one word: pong\"}]}") \
    || fail E_SMOKE "Anthropic /v1/messages failed"
  [[ "${ant,,}" == *"pong"* ]] || fail E_SMOKE "Anthropic reply did not contain 'pong': $ant"

  local metrics
  metrics=$(curl -fsS --max-time 10 "$base/metrics") || fail E_SMOKE "/metrics failed"
  [[ "$metrics" == *"tensorfold:max_context_tokens"* ]] || fail E_SMOKE "/metrics missing expected counters"

  log "Smoke test passed: OpenAI /v1/chat/completions, Anthropic /v1/messages, and /metrics all healthy on $base."
}
