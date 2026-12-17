#!/usr/bin/env bash
# hang-capture - snapshot the evidence while the engine looks hung: a request stuck, service.sh status
# still "up", rank 0's log silent after a request's first line, often one core pegged at 100 %.
# Does not restart the service. ATTACH=1 enables perf and debugger attachment, which can briefly
# pause processes and requires privileges. Run BEFORE service.sh stop - a stop throws away
# exactly the state this tool is for.
#
#   scripts/hang-capture.sh [output-dir]      # default $DSGB10_HOME/logs/hang-<timestamp>
#
# Into the output dir:
#   spinning-threads.txt   rank 0's threads by CPU ticks over 2 s: the busy one, its core, its name
#   gdb-rank0.txt          a backtrace of every rank-0 thread: what it waits in, or spins in
#   gdb-front.txt          the same for the front-end
#   perf.txt               a 4 s profile of the hottest thread, function level
#   gpu-rank0.txt worker-<host>.txt   GPU use and spinning threads at rank 0 and the workers
#   gdb-worker-<host>.txt  a worker's thread stacks, when ssh there can attach gdb (best effort)
#   tail-service.log tail-rank0.log tail-front.log   the last 60 lines of each log
# Treat the capture as sensitive; inspect and redact before sharing.
set -u
umask 077
export LC_ALL=C

H=${DSGB10_HOME:-$HOME/dsgb10/service}
OUT=${1:-$H/logs/hang-$(date +%Y%m%d-%H%M%S)}
mkdir -p -- "$(dirname -- "$OUT")" && mkdir -- "$OUT" || exit 1
LOGS=$H/logs
RANK0=$(pgrep -ox dsgb10_rank | head -1)  # rank 0 is this node's; the workers' ranks are not local
FRONT=$(pgrep -ox dsfront | head -1)
echo "hang-capture: $OUT (rank 0 pid ${RANK0:-none}, front pid ${FRONT:-none})"

# /proc/pid/stat's fields after the comm (which may hold spaces) shift by two: what follows ") " starts at
# the state (field 3), so utime is 12, stime 13 and psr 37 of that tail.
stat_tail() { local line; line=$(cat "/proc/$RANK0/task/$1/stat" 2>/dev/null) || return 1; echo "${line#*) }"; }

# rank 0's threads by CPU ticks: two samples 2 s apart, the movers first
if [ -n "$RANK0" ]; then
  snap() { for t in /proc/"$RANK0"/task/*; do
             rest=$(stat_tail "$(basename "$t")") || continue
             set -- $rest
             echo "$(basename "$t")" "$((${12} + ${13}))" "${37}" "$(cat "$t/comm" 2>/dev/null)"
           done; }
  snap > "$OUT/.spin.a"; sleep 2; snap > "$OUT/.spin.b"
  join -j1 <(sort -k1,1 "$OUT/.spin.a" | awk '{print $1, $2}') \
           <(sort -k1,1 "$OUT/.spin.b" | awk '{print $1, $2}') |
    awk '{d = $3 - $2; if (d > 0) print d, $1}' | sort -rn | head -8 > "$OUT/.spin.top"
  : > "$OUT/spinning-threads.txt"
  while read -r d tid; do
    [ -n "$d" ] || continue
    rest=$(stat_tail "$tid") || continue
    set -- $rest
    printf '%6d ticks in 2 s  tid %-6s cpu %-3s %s\n' "$d" "$tid" "${37}" \
      "$(cat "/proc/$RANK0/task/$tid/comm" 2>/dev/null)" >> "$OUT/spinning-threads.txt"
  done < "$OUT/.spin.top"
  rm -f "$OUT/.spin.a" "$OUT/.spin.b" "$OUT/.spin.top"
  echo "-- threads that moved (full list in spinning-threads.txt):"
  head -4 "$OUT/spinning-threads.txt" | sed 's/^/   /'
  # what the hottest thread runs, function level (its tid is the 7th field of the line above)
  TOP=$(awk 'NR == 1 { print $7 }' "$OUT/spinning-threads.txt")
  if [[ ${ATTACH:-0} == 1 && -n ${TOP:-} ]] && command -v perf > /dev/null; then
    sudo -n perf record -F 199 -g -t "$TOP" -o "$OUT/perf.data" -- sleep 4 > /dev/null 2>&1 \
      && sudo -n perf report --stdio --no-children -i "$OUT/perf.data" 2>/dev/null | head -60 > "$OUT/perf.txt"
    [ -s "$OUT/perf.txt" ] && echo "-- perf of tid $TOP, head:" && head -12 "$OUT/perf.txt" | sed 's/^/   /'
  fi
  # every rank-0 thread's stack (sudo: a running process is not gdb's descendant, ptrace_scope)
  if [[ ${ATTACH:-0} == 1 ]]; then
  sudo -n gdb -p "$RANK0" -batch -ex "set pagination off" -ex "thread apply all bt 25" \
    > "$OUT/gdb-rank0.txt" 2>&1 || gdb -p "$RANK0" -batch -ex "set pagination off" \
    -ex "thread apply all bt 25" > "$OUT/gdb-rank0.txt" 2>&1
  echo "-- rank 0 backtraces: $(grep -c '^#' "$OUT/gdb-rank0.txt" 2>/dev/null) frames in gdb-rank0.txt"
  fi
fi
if [[ ${ATTACH:-0} == 1 && -n $FRONT ]]; then
  sudo -n gdb -p "$FRONT" -batch -ex "set pagination off" -ex "thread apply all bt 15" \
    > "$OUT/gdb-front.txt" 2>&1 || true
fi

# GPU state here, and at the workers over the fleet file's ssh targets: GPU, threads, main-thread stack
nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used,temperature.gpu --format=csv,noheader \
  > "$OUT/gpu-rank0.txt" 2>&1
FLEET_FILE=${FLEET_FILE:-${FLEET:-$HOME/fleet.conf}}
WORKERS=${WORKERS:-$(grep -h '^RANK[123]_SSH=' "$FLEET_FILE" 2>/dev/null | cut -d= -f2)}
for w in $WORKERS; do
  [[ $w =~ ^[[:alnum:]_][[:alnum:]_.@-]*$ ]] || { echo 'invalid worker'; exit 1; }
  host=${w#*@}
  {
    echo "== GPU"; ssh -o BatchMode=yes -o ConnectTimeout=8 "$w" \
      "nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader"
    echo "== threads (ticks in 2 s)"; ssh -o BatchMode=yes -o ConnectTimeout=8 "$w" bash -s <<'EOS'
export LC_ALL=C
p=$(pgrep -ox dsgb10_rank | head -1); [ -n "$p" ] || exit 0
snap() { for t in /proc/"$p"/task/*; do line=$(cat "$t/stat" 2>/dev/null) || continue; rest=${line#*) }; set -- $rest; echo "$(basename "$t")" "$(( ${12} + ${13} ))" "${37}" "$(cat "$t/comm" 2>/dev/null)"; done; }
umask 077
d=$(mktemp -d) || exit 1
trap 'rm -f -- "$d/a" "$d/b"; rmdir -- "$d"' EXIT
snap > "$d/a"; sleep 2; snap > "$d/b"
join -j1 <(sort -k1,1 "$d/a" | awk '{print $1,$2}') <(sort -k1,1 "$d/b" | awk '{print $1,$2}') \
  | awk '{d=$3-$2; if (d>0) print d, $1}' | sort -rn | head -5
EOS
    echo "== rank log tail"; ssh -o BatchMode=yes -o ConnectTimeout=8 "$w" \
      "tail -n 2 ~/dsgb10/service/logs/rank.*.log 2>/dev/null"
  } > "$OUT/worker-$host.txt" 2>&1
  [[ ${ATTACH:-0} == 1 ]] || continue
  # the worker's thread stacks (best effort: needs passwordless sudo for gdb there; a worker stuck with
  # rank 0 in the same call is what pins the path)
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$w" \
    "p=\$(pgrep -ox dsgb10_rank | head -1); [ -n \"\$p\" ] && timeout 60 sudo -n gdb -p \$p -batch -ex 'set pagination off' -ex 'thread apply all bt 20'" \
    > "$OUT/gdb-worker-$host.txt" 2>&1
done

for l in service rank.0 front; do
  [ -f "$LOGS/$l.log" ] && tail -n 60 "$LOGS/$l.log" > "$OUT/tail-$l.log"
done
echo "-- done: private capture in $OUT; inspect and redact before sharing"
