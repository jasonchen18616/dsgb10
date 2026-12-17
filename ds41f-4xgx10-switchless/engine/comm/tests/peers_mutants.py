#!/usr/bin/env python3
"""Checks that peers_model.cpp has teeth: each deliberate bug in peers.h below must make it fail.
A surviving mutant is a finding: a property is missing from the model, or the mutated code is redundant.
Run from the repository's ds41f-4xgx10-switchless directory: python3 engine/comm/tests/peers_mutants.py
"""
import pathlib
import subprocess
import sys
import tempfile

TARGET = pathlib.Path("engine/comm/peers.h")
MODEL = TARGET.parent / "tests" / "peers_model.cpp"
TIMEOUT_S = 300  # a mutant that makes the search diverge counts as killed
BROKEN = ["[build failed]"]

UP = "constexpr Step kUp[] = {Step::kBarrier, Step::kStartProxy, Step::kBarrier};"
DOWN = "constexpr Step kDown[] = {Step::kBarrier, Step::kStopProxy, Step::kJoinProxy, Step::kBarrier, Step::kClose};"
CHECK = "  v.gone = next & kWatch ? kNext : prev & kWatch ? kPrev : kNone;"

# (the bug in plain words, exact text to find, text to put in its place); each text occurs once in TARGET
MUTANTS = [
    ("the look ignores the socket to the next rank",
     CHECK, "  v.gone = prev & kWatch ? kPrev : kNone;"),
    ("the look ignores the socket to the previous rank",
     CHECK, "  v.gone = next & kWatch ? kNext : kNone;"),
    ("the look never finds a neighbour gone",
     CHECK, "  v.gone = kNone;"),
    ("the look blames the other neighbour",
     CHECK, "  v.gone = next & kWatch ? kPrev : prev & kWatch ? kNext : kNone;"),
    ("the look takes data to read for a closed socket",
     "constexpr unsigned kWatch = kClosed;", "constexpr unsigned kWatch = kData;"),
    ("the look takes data to read for a closed socket too",
     "constexpr unsigned kWatch = kClosed;", "constexpr unsigned kWatch = kClosed | kData;"),
    ("a rank that leaves on a look does not shut its sockets first (they close when the process is torn down)",
     "  v.shut = v.gone != kNone;", "  v.shut = false;"),
    ("a rank whose read or write finds the neighbour gone does not shut its sockets (an abort's core held them)",
     "inline Verdict lost(Side s) { return {s, true}; }", "inline Verdict lost(Side s) { return {s, false}; }"),
    ("the proxy goes on looking after it was told to stop",
     "inline bool proxy_runs(bool told_to_stop) { return !told_to_stop; }",
     "inline bool proxy_runs(bool) { return true; }"),
    ("the proxy never looks",
     "inline bool proxy_runs(bool told_to_stop) { return !told_to_stop; }",
     "inline bool proxy_runs(bool) { return false; }"),
    ("start: no barrier before the proxy",
     UP, "constexpr Step kUp[] = {Step::kStartProxy, Step::kBarrier};"),
    ("start: no barrier after the proxy",
     UP, "constexpr Step kUp[] = {Step::kBarrier, Step::kStartProxy};"),
    ("start: the proxy only after both barriers",
     UP, "constexpr Step kUp[] = {Step::kBarrier, Step::kBarrier, Step::kStartProxy};"),
    ("start: no proxy",
     UP, "constexpr Step kUp[] = {Step::kBarrier, Step::kBarrier};"),
    ("stop: no barrier before the proxy stops",
     DOWN, "constexpr Step kDown[] = {Step::kStopProxy, Step::kJoinProxy, Step::kBarrier, Step::kClose};"),
    ("stop: no barrier between the proxy's end and the sockets' closing",
     DOWN, "constexpr Step kDown[] = {Step::kBarrier, Step::kStopProxy, Step::kJoinProxy, Step::kClose};"),
    ("stop: the sockets close before the second barrier",
     DOWN, "constexpr Step kDown[] = {Step::kBarrier, Step::kStopProxy, Step::kJoinProxy, Step::kClose, Step::kBarrier};"),
    ("stop: the proxy is told to stop and not waited for",
     DOWN, "constexpr Step kDown[] = {Step::kBarrier, Step::kStopProxy, Step::kBarrier, Step::kClose};"),
    ("stop: the proxy is waited for only after the second barrier",
     DOWN, "constexpr Step kDown[] = {Step::kBarrier, Step::kStopProxy, Step::kBarrier, Step::kJoinProxy, Step::kClose};"),
    ("stop: the proxy is waited for and never told to stop",
     DOWN, "constexpr Step kDown[] = {Step::kBarrier, Step::kJoinProxy, Step::kBarrier, Step::kClose};"),
    ("stop: the proxy stops only after both barriers",
     DOWN, "constexpr Step kDown[] = {Step::kBarrier, Step::kBarrier, Step::kStopProxy, Step::kJoinProxy, Step::kClose};"),
    ("stop: the sockets are left for the process's end to close",
     DOWN, "constexpr Step kDown[] = {Step::kBarrier, Step::kStopProxy, Step::kJoinProxy, Step::kBarrier};"),
]


def test(header):
    # Never mutate a source header in place: a concurrent build must not pick up a mutant.
    with tempfile.TemporaryDirectory() as tmp:
        target = pathlib.Path(tmp) / TARGET.relative_to('engine')
        target.parent.mkdir(parents=True)
        target.write_text(header)
        binary = pathlib.Path(tmp) / 'check'
        try:
            compiled = subprocess.run(['c++', '-std=c++17', '-O2', '-I', tmp, '-o', binary, MODEL],
                                      capture_output=True, text=True, timeout=TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess([], 1, '', '[build failed] compile timeout')
        if compiled.returncode:
            compiled.stderr = '[build failed] ' + compiled.stderr
            return compiled
        try:
            return subprocess.run([binary], capture_output=True, text=True, timeout=TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired:
            return None


def main():
    original = TARGET.read_text()
    if any(l.startswith("#include") for l in original.splitlines()):
        print("peers.h is not a pure core: it includes a header")
        return 2
    base = test(original)
    if base is None or base.returncode != 0:
        print("the model fails before any mutation: every mutant would look killed")
        return 2
    survived = 0
    for name, old, new in MUTANTS:
        if original.count(old) != 1:
            print("STALE     %s: the code it mutates has changed" % name)
            survived += 1
            continue
        r = test(original.replace(old, new))
        out = "" if r is None else r.stdout + r.stderr
        if r is not None and any(b in out for b in BROKEN):
            print("BROKEN    %s: the mutant did not build" % name)
            survived += 1
        elif r is None or r.returncode != 0:
            lines = [l for l in out.strip().splitlines() if not l.startswith("  ")] or ["?"]
            why = "timeout" if r is None else lines[-1][:110]
            print("killed    %s  [%s]" % (name, why))
        else:
            print("SURVIVED  %s" % name)
            survived += 1
    print("%d of %d mutants killed" % (len(MUTANTS) - survived, len(MUTANTS)))
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
