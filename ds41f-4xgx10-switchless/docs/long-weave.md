# Cold histories during generation (2026-12-17)

The simple 20K insertion in [agent-serving](agent-serving.md) did not predict what happens when a
second large conversation opens while a resident long-context request is generating. This change
targets the latter; the default attention math and verification rules are unchanged.

## Operating policy

- The launcher sets `DSGB10_PF_LONG_ROWS=8192`, `DSGB10_PF_LONG_STEPS=3` and
  `DSGB10_PF_LONG_TARGET_US=260000`. This is a soft wall-time objective, not a guarantee. The bare
  engine keeps long rows at 0 unless configured. Long rows 0 disables adaptive widening. The existing
  `--weave-ms 0`, exact mode, no active decode, disabled slicing and short turns stay outside the policy.
- Rank 0 uses **uncached** rows, not total context. Below 32,768 or above two active decoders the
  regular window is used (recipe: 2,048). At 32K–64K the adaptive cap is 4,096; at 64K and above
  it is 8,192 for one active decoder or 6,144 for two. Short tails use at most 4,096. Idle prefill
  still uses 12,288. Oversized gaps shrink subsequent pieces. Three comfortable intervals let the
  ceiling recover. A page already being staged keeps its bounds, not an arbitrary new shape.
- Layer boundaries avoid outstanding Engram collectives. While staging or processing a larger piece,
  use finer layer slices. The final 128 positions and standalone replay retain their page and owner.
  Decode runs may verify a saved prefix and continue for multiple steps; their soft 76 ms budget is
  rounded to whole steps. No rank-local timing determines model command order. A blocked page poll
  does not consume the selected read's fairness credit.
- `DSGB10_COPY_RESUME=1` preserves a single validated solo matcher per rank. Replacement, role change,
  batch joins, cancellation, discontinuities and state commands invalidate it. `DSGB10_COPY_LOG=1`
  now suppresses routine pause spam. Level 2 enables slice details. `weave:` reports actual decode
  turns during a prompt read, generated tokens across participating streams, single-token turns,
  worst layer-slice time and estimated time from the oldest selected stream's enqueue to the first
  new sample. These are not end-to-end client timings.
- `DSGB10_VISION_RING=1` uses rank-0 BF16 rows directly in the mapped page and the existing GPU ring
  sequence. Followers contribute zeros; the root payload is neither reduced nor requantized. Bounds
  still use control sockets. Mode 2 also compares SHA-256 on every rank; mode 0 uses socket transport.
  `DSGB10_VISION_QUEUE_LAYERS=4` limits launch backlog with stream-local fences (0 disables). The
  additional supply, ViT, disk, scheduler wait and install times **overlap**. Do not sum them.
- Upgrade ranks together. Keep the same configuration on every rank; a changed profile or rank
  binary invalidates kept KV. To revert to the old policy set long rows, copy resume, vision ring and
  queue layers to 0. A binary rollback needs the previous executable and matching startup arguments.

## Four-GB10 test receipt

One controlled synthetic run per case and profile, sequential on one TP4 fleet, direct transport,
12 × 1,048,576 positions and 12 GiB session pool/rank. Same frontend for the old and new fork.
The stock [Mia v1.5 reference](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/tree/2e1ff66c5d92eb34c5d37463d8ae83af40535ae2)
used its 512-row active window and 5/4 draft settings; native builds used 4/5. These are profile
comparisons, not isolated kernel speedups. No user messages or images were replayed.

Prime ~275K history, resend it (all but one token reused), wait for 144 content events, then start
a different ~211K conversation with zero KV reuse. Use the Chat API common to the three builds.
Times are client first content for the cold request. Decode rate is resident tokens generated during
engine prefill, divided by that interval, not whole-request throughput. Max gap is measured between
resident content events intersecting the wait. A shorter 1,792-token Mia text trial ran out of output
before the reader finished and is excluded; the full text comparison uses 4,096 tokens on all builds.

| Case | Profile | Cold TTFT (s) | Resident tok/s | Worst gap (ms) | Chunks | Decode turns / singles |
|---|---|---:|---:|---:|---:|---:|
| Text, 210,962 | `345cad2` | 27.99 | 15.23 | 106.67 | 104 | 314 / 251 |
| Text, 210,962 | Mia `2e1ff66` | 67.13 | 37.80 | 74.13 | 413 | 1,241 / 473 |
| Text, 210,962 | New | 25.08 | 25.99 | 208.16 | 28 | 110 / 1 |
| 4 × 720p, 210,970 | `345cad2` | 30.75 | 15.03 | 288.40 | 104 | 314 / 241 |
| 4 × 720p, 210,970 | New | 26.04 | 27.49 | 264.19 | 28 | 118 / 0 |
| Varied + 4 × 720p, 210,963 | `345cad2` | 32.28 | 13.69 | 288.65 | 104 | 314 / 239 |
| Varied + 4 × 720p, 210,963 | New | 27.06 | 24.66 | 272.99 | 28 | 118 / 2 |

The new and old fork hashes, lengths and cache counts matched for all three prime/cold/resident sets.
Mia's resident text differed, so its output rate is also subject to different speculation acceptance.
Its idle 275K text prime was faster (18.30 vs 20.82 s), and its stream was smoother. The new policy
deliberately prioritizes a shorter wait on the second chat. A two-step trial got text in 22.29 s but
only 19.30 resident tok/s. We chose three steps. The four-image sample issued four real cold encodes;
ViT took 1.40 s on the worker, but direct page install took 31 ms total. Large archives with hundreds
of fresh pictures can still be encoder-bound.

The resident figures above are progress during a competing cold prefill, not standalone decode
speed. An earlier dedicated C1 code-decode test (before this tuning) measured 150.71 tok/s for the
integrated native fork versus 148.55 for Mia and 147.27 for the older fork. Thus our single-stream
decoder was already comparable or slightly ahead in that small two-repetition comparison. The RC's
single code smoke during final validation measured 159.93 tok/s. Different sharing weights explain
why Mia can lead during overlap while our steady single-stream decode remains at least on par.

```sh
# Run from ds41f-4xgx10-switchless. Test only on an isolated lab instance with a fresh cache per profile.
python3 tools/long_weave.py --seed 27 --output 4096 --out text.json --rank-log /path/to/rank.0.log
python3 tools/long_weave.py --seed 19 --output 1792 --images 4 --out image.json --rank-log /path/to/rank.0.log
python3 tools/long_weave.py --seed 41 --output 1792 --images 4 --varied --out varied.json --rank-log /path/to/rank.0.log
python3 tools/copy_weave_test.py --rank-log /path/to/rank.0.log
```

The live prediction check matched the uninterrupted 1,024-token output with 758 copy drafts accepted.
The three-protocol checks, 8/8 concurrent vs solo, 8/8 saved replies, EXIF and 1,000 distinct 96×96
images passed. The last case encoded 998 images and read two from disk; a full resend hit 185,080 of
185,081 positions and transmitted zero image rows. Addition, replacement and post-cancel follow-up passed.
The video check was skipped (no PyAV). Only the direct fleet was tested live, not a physical switchless ring.

## First production observations

The default launcher for `v1.6.0-rc.1` carries this profile. In its first live test, five requests
with zero KV reuse and 256K–747K prompt tokens logged 11,489–12,379 tok/s uncached prefill
(about 11,870 tok/s weighted over 187.13 seconds). The 747,076-token request reached its first
token in 65.026 seconds; the other four were 352,201, 256,263, 553,990 and 311,715 tokens.
The 352K and 256K requests carried 43 and 50 page-cached images, with no new ViT encodes.
These large cold reads had no recorded decoder interleaving during their lifetime. This is
complementary production evidence, not a substitute for the controlled overlapping runs above.
