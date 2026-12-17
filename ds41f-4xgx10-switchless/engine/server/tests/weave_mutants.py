#!/usr/bin/env python3
"""Checks that weave_model.cpp has teeth: each deliberate bug in weave.h below must make it fail.
A surviving mutant is a finding: a property is missing from the model, or the mutated code is redundant.
Run from the repository's ds41f-4xgx10-switchless directory: python3 engine/server/tests/weave_mutants.py
"""
import pathlib
import subprocess
import sys
import tempfile

TARGET = pathlib.Path("engine/server/weave.h")
MODEL = TARGET.parent / "tests" / "weave_model.cpp"
TIMEOUT_S = 300  # a mutant that makes the search diverge counts as killed
BROKEN = ["[build failed]"]

# (the bug in plain words, exact text to find, text to put in its place); each text occurs once in TARGET
MUTANTS = [
    ("a chunk after another read's goes on from that read's prefill state",
     "  p.fresh = pf.serial != e.serial || pf.end != e.pos;", "  p.fresh = pf.end != e.pos;"),
    ("a chunk is never marked fresh",
     "  p.fresh = pf.serial != e.serial || pf.end != e.pos;", "  p.fresh = false;"),
    ("the last prefill command is not recorded",
     "  pf = {e.serial, e.pos + p.rows};\n", ""),
    ("a CED remainder shorter than the replay is parted from the chunk before it",
     "  p.more = rest > 0 && e.ced && rest < replay;", "  p.more = false;"),
    ("a remainder of exactly the replay is not a chunk of its own",
     "e.ced && rest < replay;", "e.ced && rest <= replay;"),
    ("lookups are started ahead whatever comes next",
     "  p.lookahead = rest > 0 && (p.more || e.again);", "  p.lookahead = rest > 0;"),
    ("lookups are never started ahead for a read in turn",
     "  p.lookahead = rest > 0 && (p.more || e.again);", "  p.lookahead = rest > 0 && p.more;"),
    ("lookups are started ahead past the prompt's end",
     "  p.lookahead = rest > 0 && (p.more || e.again);", "  p.lookahead = p.more || e.again;"),
    ("the longest-waiting read never has a chunk of its own",
     "  const bool waited = no % kWaitedEvery == 0;", "  const bool waited = false;"),
    ("every chunk goes to the longest-waiting read (a short read waits for the long ones)",
     "  const bool waited = no % kWaitedEvery == 0;", "  const bool waited = true;"),
    ("the longest read has the chunk",
     "k->n - k->pos < it->n - it->pos) it = k;", "k->n - k->pos > it->n - it->pos) it = k;"),
    ("a new read passes for the one that waited longest",
     "    e.picked = picks;\n", ""),
    ("reads share a serial",
     "    e.serial = ++reads;", "    e.serial = 1;"),
    ("a run is not recorded (the requests decoding have run after run; a new read waits for one)",
     "  void ran() { decode_due = false; }", "  void ran() {}"),
    ("the requests decoding have no run after a chunk",
     "    decode_due = true;\n", ""),
    ("a chunk is not counted for the read that had it",
     "    it->picked = picks;\n", ""),
    ("the next chunk is always taken for the same read's",
     "    it->again = it->pos < it->n && pick(first, last, picks + 1) == it;", "    it->again = it->pos < it->n;"),
    ("the next chunk is never taken for the same read's",
     "    it->again = it->pos < it->n && pick(first, last, picks + 1) == it;", "    it->again = false;"),
    ("a turn cut by the interleave never ends",
     "  if (turn < slice) return false;", "  if (true) return false;"),
    ("a turn cut by the interleave ends at its first run",
     "  if (turn < slice) return false;", "  if (false) return false;"),
    ("a run of a turn that is used up may decode nothing",
     "inline int turn_left(int turn, int slice) { return std::max(1, slice - turn); }",
     "inline int turn_left(int turn, int slice) { return slice - turn + 1; }"),
    ("a spent turn's count is kept",
     "  turn = 0;\n  return true;", "  return true;"),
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
    includes = [l for l in original.splitlines() if l.startswith("#include")]
    if includes != ["#include <algorithm>", "#include <cstdint>"]:
        print("weave.h is not a pure core: it includes more than <algorithm> and <cstdint>")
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
            why = "timeout" if r is None else (out.strip().splitlines() or ["?"])[0][:110]
            print("killed    %s  [%s]" % (name, why))
        else:
            print("SURVIVED  %s" % name)
            survived += 1
    print("%d of %d mutants killed" % (len(MUTANTS) - survived, len(MUTANTS)))
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
