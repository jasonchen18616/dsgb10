#!/usr/bin/env bash
# Default configuration for DeepSeek-V4.1-Flash-1214 on 4x DGX Spark (TP=4).
# Copy scripts/local.sh.example to scripts/local.sh to override locally (gitignored).
# Exported environment variables always take precedence over scripts/local.sh.

# --- Nodes (rank 0 is this Spark) -------------------------------------------------------------------------------------
: "${WORKER:=spark2}"
: "${WORKER2:=spark3}"
: "${WORKER3:=spark4}"

# --- Fabric: switch (default, ./start.sh) or ring (./start-switchless.sh) ---------------------------------------------
: "${FABRIC_MODE:=switch}"          # switch | ring
: "${NEXT_DEV0:=rocep1s0f1}"        # switch: both rails on f1; ring: f0 -> next, f1 <- prev
: "${NEXT_DEV1:=roceP2p1s0f1}"
: "${PREV_DEV0:=rocep1s0f1}"
: "${PREV_DEV1:=roceP2p1s0f1}"
: "${GID_INDEX:=3}"

# --- Checkpoint and rank weight files ---------------------------------------------------------------------------------
: "${DERISKED:=0}"                  # 0 = deepseek-ai/DeepSeek-V4.1-Flash-1214; 1 = Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8
if [[ "$DERISKED" == 1 ]]; then
  : "${HF_REPO:=Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8}"
  : "${HF_REVISION:=aa4197369d1c97db667bf5ae2f0cdd40b8489311}"
  : "${MODEL_NAME:=DeepSeek-V4.1-Flash-1214-DERISKED-FP8}"
  : "${CHECKPOINT_DIR:=$HOME/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-FP8}"
  : "${WEIGHTS_SUBDIR:=ds41f-1214-derisked}" # stored at ~/dsgb10/{weights,engram}/$WEIGHTS_SUBDIR on every rank
elif [[ "$DERISKED" == 0 ]]; then
  : "${HF_REPO:=deepseek-ai/DeepSeek-V4.1-Flash-1214}"
  : "${HF_REVISION:=8108c1f477ea07125394e8be834696f6f9b13cfe}"
  : "${MODEL_NAME:=DeepSeek-V4.1-Flash-1214}"
  : "${CHECKPOINT_DIR:=$HOME/models/hf/DeepSeek-V4.1-Flash-1214}"
  : "${WEIGHTS_SUBDIR:=ds41f-1214}"   # stored at ~/dsgb10/{weights,engram}/$WEIGHTS_SUBDIR on every rank
else
  printf '[E_CONFIG] DERISKED must be 0 or 1 (got: %s)\n' "$DERISKED" >&2
  exit 1
fi
if [[ "$DERISKED" == 1 && "$CHECKPOINT_DIR" == "$HOME/models/hf/DeepSeek-V4.1-Flash-1214" ]]; then
  printf '[E_CONFIG] DERISKED=1 cannot reuse the regular CHECKPOINT_DIR (%s); remove CHECKPOINT_DIR from scripts/local.sh or set a separate path.\n' "$CHECKPOINT_DIR" >&2
  exit 1
fi
: "${FLEET_FILE:=$HOME/fleet.conf}"

# --- Endpoint ---------------------------------------------------------------------------------------------------------
: "${PORT:=8888}"
: "${API_KEY_FILE:=none}"           # none = unauthenticated LAN serving; or path to a mode-600 key file
: "${LISTEN_ADDRS:=auto}"           # auto = loopback + all local non-docker IPv4 addresses, or space-separated list
: "${MAX_CTX:=1048576}"
: "${SLOTS:=12}"
: "${BIG_SLOTS:=$SLOTS}"
: "${ENCODING:=1214}"               # 1214 = DeepSeek-V4.1-Flash-1214 tokenize_prompt (prompt-injection safe)
: "${PREDICTION:=1}"                # 1 = accept OpenAI `prediction` copy-draft field
: "${THINKING:=0}"                  # 0 = off unless requested; 1 = on by default
: "${TABLE_SESSIONS:=512}"          # frontend prefix-reuse table session cap (--table-sessions)
: "${TABLE_TOKENS:=16777216}"       # frontend prefix-reuse table aggregate token cap (--table-tokens)

# --- Native image encoder and optional legacy video sidecar -----------------------------------------------------------
: "${DSGB10_VISION_WEIGHTS:=}"       # rank-0 manifest (every rank with SP4); independent of video
: "${DSGB10_VISION_SP4:=0}"          # 1 = idle single-image sequence parallelism, 2 = also verify locally
: "${DSGB10_VISION_CACHE_DIR:=}"     # opt-in private storage outside the repository
: "${VISION:=1}"                    # 1 = run the legacy video sidecar (not needed for native images)
: "${VISION_PORT:=18950}"           # localhost-only TCP port for the vision side-encoder
: "${VISION_MAX_IMAGES:=100}"       # max images/frames per request (up to 100)
: "${VISION_MAX_ROWS:=55000}"       # max image tokens per request
: "${VISION_PYTHON:=auto}"          # auto = find python with torch+PIL+safetensors, or explicit path

# --- Engine optimization stack (DeepSeek-V4.1-Flash on GB10) ---------------------------------------------------------
: "${OEA:=off}"                       # off = strictly lossless multi-user MoE; set 4,12,9 for +15-16% c16 tok/s
: "${END_EARLY:=1}"                 # 1 = send DONE on the step a request finishes (DSGB10_END_EARLY=1, lossless)
: "${COPY_DRAFTS:=1}"
: "${GSAMPLE:=2}"
: "${GCOUPLE:=0}"
: "${CF_MLP_FILE:=~/cfmlp_cml.bin}"
: "${PREFILL_ROWS:=12288}"           # idle window, not the size of a typical warm turn
: "${RING_CAP_BYTES:=16777216}"
: "${SESSION_MARGIN_GIB:=3.25}"       # device and available-host headroom after Engram
: "${WEAVE_ROWS:=2048}"              # short or busy interleaved prefill window
: "${WEAVE_MS:=76}"                  # 0 disables interleaving
: "${DSGB10_PF_LONG_ROWS:=8192}"     # long cold suffix, one or two decoders; 0 disables
: "${DSGB10_PF_LONG_STEPS:=3}"       # upper bound on a long-read decode turn
: "${DSGB10_PF_LONG_TARGET_US:=260000}" # soft first-emission gap target
: "${DSGB10_VISION_RING:=1}"         # 0 host, 1 mapped ring, 2 also compare SHA-256 across ranks
: "${DSGB10_VISION_QUEUE_LAYERS:=4}" # limit queued ViT blocks on rank 0; 0 for unbounded
: "${DSGB10_COPY_RESUME:=1}"         # carry a validated solo matcher across planned pauses
: "${DSGB10_SSE_PACE_MS:=0}"         # agent clients: immediate delivery by default
: "${ENGINE_EXTRA_ARGS:=}"
: "${FRONT_EXTRA_ARGS:=}"

# --- Operations -------------------------------------------------------------------------------------------------------
: "${DRY_RUN:=0}"
: "${REBUILD:=0}"                   # 1 = force rebuild of engine and frontend binaries
: "${AUTO_DOWNLOAD:=1}"             # 1 = auto-download, convert, and distribute 1214 weights if missing
: "${FORCE_PREPARE:=0}"             # 1 = force re-conversion even if rank files already exist
: "${SKIP_SMOKE:=0}"
: "${LOG_KEEP:=10}"
: "${LOG_ARCHIVE_DIR:=$HOME/dsgb10/archives}"
