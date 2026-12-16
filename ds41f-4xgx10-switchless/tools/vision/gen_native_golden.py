#!/usr/bin/env python3
"""Export a native-vision golden pair from the publisher's PyTorch vision tower.

Run inside the vision container:
  python3 tools/vision/gen_native_golden.py --out <dir>
It writes patches.bin (bf16 [nvit_h*nvit_w][588]), rows.bin (bf16 [rows][5120]) and meta.txt.
"""
import argparse, io, json, os, random, struct, sys

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/home/jason/models/modelscope/DeepSeek-V4.1-Flash-1214")
ap.add_argument("--out", required=True)
ap.add_argument("--width", type=int, default=320)
ap.add_argument("--height", type=int, default=213)
ap.add_argument("--seed", type=int, default=12345)
a = ap.parse_args()

# vision_encoder.py parses its command line at import time
sys.argv = ["vision_encoder.py", "--model", a.model]
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import torch
from PIL import Image, ImageDraw
import vision_encoder as ve

def make_png(w, h, seed):
    rng = random.Random(seed)
    im = Image.new("RGB", (w, h))
    px = im.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = ((x * 7 + y * 3 + seed) & 255, (x * 2 + y * 11) & 255, (x ^ y) & 255)
    d = ImageDraw.Draw(im)
    for i in range(12):
        x0 = rng.randrange(w); y0 = rng.randrange(h); x1 = rng.randrange(x0, w); y1 = rng.randrange(y0, h)
        d.rectangle((x0, y0, x1, y1), outline=(255, 255, 255), width=2)
    d.text((4, 4), "native vision golden %dx%d" % (w, h), fill=(255, 255, 0))
    out = io.BytesIO(); im.save(out, format="PNG"); return out.getvalue()

raw = make_png(a.width, a.height, a.seed)
patches, types, grid = ve.measure(raw)
span, grid2 = ve.encode(patches, types, grid)
assert grid == grid2
nhvh, nhvw, nllmh, nllmw = grid
p = patches.detach().to("cpu", torch.bfloat16).reshape(-1)
s = span.detach().to("cpu", torch.bfloat16)
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "patches.bin"), "wb") as f: f.write(p.view(torch.uint16).numpy().tobytes())
with open(os.path.join(a.out, "rows.bin"), "wb") as f: f.write(s.view(torch.uint16).numpy().tobytes())
with open(os.path.join(a.out, "meta.txt"), "w") as f:
    f.write("n_vit_h %d\nn_vit_w %d\nn_llm_h %d\nn_llm_w %d\nrows %d\npatches %d\n" %
            (nhvh, nhvw, nllmh, nllmw, s.shape[0], p.numel() // 588))
with open(os.path.join(a.out, "original.png"), "wb") as f: f.write(raw)
print("wrote", a.out, "grid", grid, "rows", s.shape, "patches", p.numel())
