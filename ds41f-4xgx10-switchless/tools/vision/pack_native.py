#!/usr/bin/env python3
"""Pack the native vision-tower weights into <out>.bin + <out>.manifest.

Only the standard library is needed.  The source is the standard sharded
safetensors checkpoint (or a single model.safetensors file):

  * vision.* (259 tensors), aligner.* (4), image_{start,newline,end} (3)
  * all 266 source tensors are BF16
  * the 65 RMSNorm weights (vision.norm.weight and every
    vision.blocks.N.norm{1,2}.weight) are converted numerically BF16 -> F32;
    every other tensor, including all Linear weights/biases and the three
    delimiter vectors, is copied byte for byte as BF16.

The binary stores tensors in name order, each at a 256-byte-aligned offset,
with zero padding.  The sidecar manifest is line-oriented plain text::

    format dsvision-weights-v1
    data_file vision_weights.bin
    data_bytes ...
    ...
    [weights]
    # name offset bytes dtype rows cols shape
    aligner.w1.weight 0 94371840 BF16 5120 9216 5120x9216
    ...

Example::

    python3 tools/vision/pack_native.py \
        --model-dir /models --out /path/to/vision_weights
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
from array import array
from pathlib import Path
from typing import Dict, List, Tuple

ALIGNMENT = 256
IO_CHUNK = 8 << 20
MAX_HEADER_BYTES = 100 << 20
DELIMITERS = ("image_start", "image_newline", "image_end")

EXPECTED_TENSOR_COUNT = 266
EXPECTED_VISION_COUNT = 259
EXPECTED_ALIGNER_COUNT = 4
EXPECTED_NORM_COUNT = 65
EXPECTED_PARAMETERS = 485_268_480
EXPECTED_SOURCE_BF16_BYTES = 970_536_960
EXPECTED_BF16_BYTES = 970_403_840
EXPECTED_F32_BYTES = 266_240

_NORM_NAME_RE = re.compile(r"vision\.blocks\.(\d+)\.norm([12])\.weight\Z")


class PackError(Exception):
    pass


def check(cond: bool, message: str) -> None:
    if not cond:
        raise PackError(message)


def is_norm_f32(name: str) -> bool:
    """True only for the 65 RMSNorm weights that the torch model holds in FP32."""
    return name == "vision.norm.weight" or _NORM_NAME_RE.fullmatch(name) is not None


def _positive_int(value: object, what: str) -> int:
    check(type(value) is int and value > 0, f"{what}: expected a positive integer, got {value!r}")
    return int(value)  # type: ignore[arg-type]


def expected_shapes(cfg: dict) -> Dict[str, Tuple[int, ...]]:
    """Derive the complete 266-tensor name/shape inventory from config.json."""
    vc = cfg.get("vision_config")
    check(isinstance(vc, dict), "config.json has no vision_config object")
    tc = cfg.get("text_config", {})
    check(isinstance(tc, dict), "config.json text_config is not an object")
    check(vc.get("model_type") == "deepseek_v41_vision", "unexpected vision_config.model_type")

    text_dim = _positive_int(tc.get("hidden_size", cfg.get("hidden_size")), "text hidden_size")
    dim = _positive_int(vc.get("hidden_size"), "vision_config.hidden_size")
    layers = _positive_int(vc.get("num_hidden_layers"), "vision_config.num_hidden_layers")
    heads = _positive_int(vc.get("num_attention_heads"), "vision_config.num_attention_heads")
    inter = _positive_int(vc.get("intermediate_size"), "vision_config.intermediate_size")
    patch = _positive_int(vc.get("patch_size"), "vision_config.patch_size")
    downsample = _positive_int(vc.get("downsample_ratio"), "vision_config.downsample_ratio")
    check(dim % heads == 0, "vision_config.hidden_size is not divisible by num_attention_heads")

    shapes: Dict[str, Tuple[int, ...]] = {}
    for name in DELIMITERS:
        shapes[name] = (text_dim,)

    shapes["aligner.w1.weight"] = (text_dim, dim * downsample * downsample)
    shapes["aligner.w1.bias"] = (text_dim,)
    shapes["aligner.w2.weight"] = (text_dim, text_dim)
    shapes["aligner.w2.bias"] = (text_dim,)

    shapes["vision.patch_embed.proj.weight"] = (dim, 3 * patch * patch)
    shapes["vision.patch_embed.proj.bias"] = (dim,)
    shapes["vision.norm.weight"] = (dim,)

    for layer in range(layers):
        p = f"vision.blocks.{layer}."
        shapes[p + "norm1.weight"] = (dim,)
        shapes[p + "norm2.weight"] = (dim,)
        shapes[p + "attn.wqkv.weight"] = (3 * dim, dim)
        shapes[p + "attn.wqkv.bias"] = (3 * dim,)
        shapes[p + "attn.wo.weight"] = (dim, dim)
        shapes[p + "attn.wo.bias"] = (dim,)
        shapes[p + "mlp.w1.weight"] = (2 * inter, dim)
        shapes[p + "mlp.w2.weight"] = (dim, inter)

    check(len(shapes) == EXPECTED_TENSOR_COUNT,
          f"expected {EXPECTED_TENSOR_COUNT} tensors from config.json, derived {len(shapes)}")
    vision_count = sum(1 for k in shapes if k.startswith("vision."))
    aligner_count = sum(1 for k in shapes if k.startswith("aligner."))
    check(vision_count == EXPECTED_VISION_COUNT, f"vision tensor count is {vision_count}, expected {EXPECTED_VISION_COUNT}")
    check(aligner_count == EXPECTED_ALIGNER_COUNT, f"aligner tensor count is {aligner_count}, expected {EXPECTED_ALIGNER_COUNT}")
    norm_count = sum(1 for k in shapes if is_norm_f32(k))
    check(norm_count == EXPECTED_NORM_COUNT, f"RMSNorm tensor count is {norm_count}, expected {EXPECTED_NORM_COUNT}")

    params = sum(math.prod(shape) for shape in shapes.values())
    check(params == EXPECTED_PARAMETERS, f"parameter count is {params}, expected {EXPECTED_PARAMETERS}")
    return shapes


def _read_safetensors_header(f, path: Path) -> Tuple[dict, int, int]:
    file_size = os.fstat(f.fileno()).st_size
    raw = f.read(8)
    check(len(raw) == 8, f"{path}: truncated safetensors length prefix")
    header_len = struct.unpack("<Q", raw)[0]
    check(0 < header_len <= MAX_HEADER_BYTES, f"{path}: invalid safetensors header length {header_len}")
    base = 8 + header_len
    check(base <= file_size, f"{path}: header extends past end of file")
    f.seek(8)
    raw_header = f.read(header_len)
    check(len(raw_header) == header_len, f"{path}: truncated safetensors header")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackError(f"{path}: invalid safetensors JSON header: {exc}") from exc
    check(isinstance(header, dict), f"{path}: safetensors header is not an object")
    return header, base, file_size


def _tensor_from_header(path: Path, name: str, header: dict, base: int, file_size: int) -> dict:
    check(name in header, f"{path}: header has no entry for {name}")
    entry = header[name]
    check(isinstance(entry, dict), f"{path}: malformed header entry for {name}")
    check(entry.get("dtype") == "BF16", f"{name}: source dtype is {entry.get('dtype')!r}, expected BF16")
    shape = entry.get("shape")
    check(isinstance(shape, list) and len(shape) in (1, 2) and
          all(type(x) is int and x > 0 for x in shape),
          f"{name}: unsupported or invalid shape {shape!r}")
    offsets = entry.get("data_offsets")
    check(isinstance(offsets, list) and len(offsets) == 2 and
          all(type(x) is int for x in offsets),
          f"{name}: invalid data_offsets {offsets!r}")
    start, end = offsets
    data_len = file_size - base
    check(0 <= start <= end <= data_len, f"{name}: data_offsets [{start}, {end}) outside shard data ({data_len} bytes)")
    nbytes = end - start
    expected = 2 * math.prod(shape)
    check(nbytes == expected, f"{name}: source byte count {nbytes} != 2 * product({shape}) = {expected}")
    return {
        "name": name,
        "shape": tuple(shape),
        "dtype": "BF16",
        "source_path": path,
        "source_file_offset": base + start,
        "nbytes": nbytes,
    }


def read_source_inventory(model_dir: Path, shapes: Dict[str, Tuple[int, ...]]) -> Tuple[List[dict], str, str]:
    index_path = model_dir / "model.safetensors.index.json"
    tensors: Dict[str, dict] = {}
    if index_path.is_file():
        index_bytes = index_path.read_bytes()
        try:
            index = json.loads(index_bytes)
        except json.JSONDecodeError as exc:
            raise PackError(f"{index_path}: invalid JSON: {exc}") from exc
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        check(isinstance(weight_map, dict) and weight_map, f"{index_path}: missing weight_map")
        selected = sorted(k for k in weight_map if k.startswith(("vision.", "aligner.", "image_")))
        check(len(selected) == EXPECTED_TENSOR_COUNT,
              f"checkpoint index names {len(selected)} vision/aligner/image_* tensors, expected {EXPECTED_TENSOR_COUNT}")
        check(sum(k.startswith("vision.") for k in selected) == EXPECTED_VISION_COUNT,
              "checkpoint index vision.* tensor count mismatch")
        check(sum(k.startswith("aligner.") for k in selected) == EXPECTED_ALIGNER_COUNT,
              "checkpoint index aligner.* tensor count mismatch")
        check(sum(k in DELIMITERS for k in selected) == len(DELIMITERS),
              "checkpoint index delimiter tensor count mismatch")

        by_shard: Dict[str, List[str]] = {}
        for name in selected:
            shard = weight_map[name]
            check(isinstance(shard, str) and shard, f"invalid shard name for {name}")
            by_shard.setdefault(shard, []).append(name)
        for shard in sorted(by_shard):
            path = model_dir / shard
            check(path.is_file(), f"missing checkpoint shard {path}")
            with open(path, "rb") as f:
                header, base, file_size = _read_safetensors_header(f, path)
            for name in by_shard[shard]:
                check(name not in tensors, f"duplicate checkpoint tensor {name}")
                tensors[name] = _tensor_from_header(path, name, header, base, file_size)
        index_sha256 = hashlib.sha256(index_bytes).hexdigest()
    else:
        path = model_dir / "model.safetensors"
        check(path.is_file(), f"neither {index_path.name} nor {path.name} exists in {model_dir}")
        with open(path, "rb") as f:
            header, base, file_size = _read_safetensors_header(f, path)
        selected = sorted(k for k in header if k != "__metadata__" and
                          k.startswith(("vision.", "aligner.", "image_")))
        check(len(selected) == EXPECTED_TENSOR_COUNT,
              f"single safetensors file names {len(selected)} vision/aligner/image_* tensors, expected {EXPECTED_TENSOR_COUNT}")
        for name in selected:
            tensors[name] = _tensor_from_header(path, name, header, base, file_size)
        index_sha256 = "none (single-file checkpoint)"

    expected_names = set(shapes)
    actual_names = set(tensors)
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        raise PackError(f"checkpoint tensor set differs from config: missing={missing[:8]} extra={extra[:8]}")
    for name in sorted(shapes):
        check(tensors[name]["shape"] == shapes[name],
              f"{name}: checkpoint shape {tensors[name]['shape']} != expected {shapes[name]}")

    ordered = [tensors[name] for name in sorted(tensors)]
    source_bytes = sum(t["nbytes"] for t in ordered)
    check(len(ordered) == EXPECTED_TENSOR_COUNT, "internal tensor count mismatch")
    check(source_bytes == EXPECTED_SOURCE_BF16_BYTES,
          f"source BF16 bytes {source_bytes} != expected {EXPECTED_SOURCE_BF16_BYTES}")
    check(sum(is_norm_f32(t["name"]) for t in ordered) == EXPECTED_NORM_COUNT, "RMSNorm inventory count mismatch")
    return ordered, index_sha256, (hashlib.sha256((model_dir / "config.json").read_bytes()).hexdigest()
                                    if (model_dir / "config.json").is_file() else "missing")


def bf16_to_f32_bytes(src: bytes) -> bytes:
    """Numerically promote little-endian BF16 bytes to little-endian F32 bytes.

    BF16 is the upper 16 bits of IEEE-754 binary32, so filling the low 16 mantissa
    bits with zero is the exact numeric promotion (including signed zero/Inf/NaN).
    """
    check(len(src) % 2 == 0, "BF16 conversion called with an odd byte count")
    a = array("H")
    a.frombytes(src)
    if sys.byteorder != "little":
        a.byteswap()
    b = array("I", (int(v) << 16 for v in a))
    check(b.itemsize == 4, "this Python build has a non-32-bit unsigned-int array type")
    if sys.byteorder != "little":
        b.byteswap()
    return b.tobytes()


def _write_all(out, hasher, data: bytes) -> None:
    out.write(data)
    hasher.update(data)


def _copy_bf16(src_path: Path, src_offset: int, nbytes: int, out, hasher) -> None:
    fd = os.open(str(src_path), os.O_RDONLY)
    try:
        done = 0
        while done < nbytes:
            chunk = os.pread(fd, min(IO_CHUNK, nbytes - done), src_offset + done)
            check(len(chunk) > 0, f"short read from {src_path} at {src_offset + done}")
            _write_all(out, hasher, chunk)
            done += len(chunk)
    finally:
        os.close(fd)


def _pread_exact(fd: int, size: int, offset: int, src_path: Path) -> bytes:
    pieces = []
    got = 0
    while got < size:
        chunk = os.pread(fd, size - got, offset + got)
        check(len(chunk) > 0, f"short read from {src_path} at {offset + got}")
        pieces.append(chunk)
        got += len(chunk)
    return pieces[0] if len(pieces) == 1 else b"".join(pieces)


def _copy_norm_f32(src_path: Path, src_offset: int, src_nbytes: int, out, hasher) -> None:
    check(src_nbytes % 2 == 0, "RMSNorm source byte count is not even")
    fd = os.open(str(src_path), os.O_RDONLY)
    try:
        done = 0
        while done < src_nbytes:
            want = min(IO_CHUNK, src_nbytes - done)
            want -= want % 2
            check(want > 0, "invalid RMSNorm chunk")
            raw = _pread_exact(fd, want, src_offset + done, src_path)
            _write_all(out, hasher, bf16_to_f32_bytes(raw))
            done += want
    finally:
        os.close(fd)


def _rows_cols(shape: Tuple[int, ...]) -> Tuple[int, int]:
    """Row-major 2-D view: cols = shape[-1], rows = numel / cols (1-D [N] -> 1 x N)."""
    cols = shape[-1] if shape else 1
    numel = math.prod(shape) if shape else 1
    return numel // cols, cols


def _strip_output_suffix(out: Path) -> Path:
    if out.suffix in (".bin", ".manifest", ".json", ".dwb"):
        return out.with_suffix("")
    return out


def pack(model_dir: Path, out_prefix: Path) -> dict:
    model_dir = model_dir.resolve()
    check(model_dir.is_dir(), f"model directory does not exist: {model_dir}")
    config_path = model_dir / "config.json"
    check(config_path.is_file(), f"missing {config_path}")
    try:
        config_bytes = config_path.read_bytes()
        cfg = json.loads(config_bytes)
    except json.JSONDecodeError as exc:
        raise PackError(f"{config_path}: invalid JSON: {exc}") from exc
    shapes = expected_shapes(cfg)
    entries, index_sha256, config_sha256 = read_source_inventory(model_dir, shapes)

    out_prefix = _strip_output_suffix(out_prefix)
    out_dir = out_prefix.parent.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_prefix.name
    bin_path = out_dir / (base + ".bin")
    manifest_path = out_dir / (base + ".manifest")

    bin_fd, bin_tmp_name = tempfile.mkstemp(prefix=base + ".bin.", suffix=".tmp", dir=str(out_dir))
    os.close(bin_fd)
    manifest_fd, manifest_tmp_name = tempfile.mkstemp(prefix=base + ".manifest.", suffix=".tmp",
                                                      dir=str(out_dir))
    os.close(manifest_fd)
    bin_tmp = Path(bin_tmp_name)
    manifest_tmp = Path(manifest_tmp_name)
    rows: List[dict] = []
    sha = hashlib.sha256()
    pos = 0
    try:
        with open(bin_tmp, "wb", buffering=IO_CHUNK) as out:
            for entry in entries:
                pad = (-pos) % ALIGNMENT
                if pad:
                    _write_all(out, sha, b"\0" * pad)
                    pos += pad
                name = entry["name"]
                shape = entry["shape"]
                src_nbytes = entry["nbytes"]
                if is_norm_f32(name):
                    dtype = "F32"
                    out_bytes = src_nbytes * 2
                    _copy_norm_f32(entry["source_path"], entry["source_file_offset"], src_nbytes, out, sha)
                else:
                    dtype = "BF16"
                    out_bytes = src_nbytes
                    _copy_bf16(entry["source_path"], entry["source_file_offset"], src_nbytes, out, sha)
                check(out_bytes == (4 if dtype == "F32" else 2) * math.prod(shape),
                      f"{name}: packed byte count mismatch")
                rows.append({"name": name, "offset": pos, "bytes": out_bytes,
                             "dtype": dtype, "shape": shape})
                pos += out_bytes
            pad = (-pos) % ALIGNMENT
            if pad:
                _write_all(out, sha, b"\0" * pad)
                pos += pad
        data_sha256 = sha.hexdigest()

        bf16_rows = [r for r in rows if r["dtype"] == "BF16"]
        f32_rows = [r for r in rows if r["dtype"] == "F32"]
        parameters = sum(math.prod(r["shape"]) for r in rows)
        tensor_bytes = sum(r["bytes"] for r in rows)
        bf16_bytes = sum(r["bytes"] for r in bf16_rows)
        f32_bytes = sum(r["bytes"] for r in f32_rows)
        source_bytes = sum(e["nbytes"] for e in entries)

        # Final pack invariants: all numbers that end up in the manifest are asserted here.
        check(len(rows) == EXPECTED_TENSOR_COUNT, "packed tensor count mismatch")
        check(len(f32_rows) == EXPECTED_NORM_COUNT, "packed F32 RMSNorm count mismatch")
        check(len(bf16_rows) == EXPECTED_TENSOR_COUNT - EXPECTED_NORM_COUNT, "packed BF16 tensor count mismatch")
        check(parameters == EXPECTED_PARAMETERS, "packed parameter count mismatch")
        check(source_bytes == EXPECTED_SOURCE_BF16_BYTES, "source BF16 byte count mismatch")
        check(bf16_bytes == EXPECTED_BF16_BYTES, "packed BF16 byte count mismatch")
        check(f32_bytes == EXPECTED_F32_BYTES, "packed F32 byte count mismatch")
        check(tensor_bytes == EXPECTED_BF16_BYTES + EXPECTED_F32_BYTES, "packed tensor byte sum mismatch")
        check(pos == bin_tmp.stat().st_size, "binary size mismatch")
        for r in rows:
            check(r["offset"] % ALIGNMENT == 0, f"{r['name']}: misaligned offset")
            rows_, cols_ = _rows_cols(r["shape"])
            r["rows"], r["cols"] = rows_, cols_
            check((4 if r["dtype"] == "F32" else 2) * rows_ * cols_ == r["bytes"],
                  f"{r['name']}: rows/cols/bytes mismatch")

        lines = [
            "# dsgb10 native vision weights manifest v1",
            "# Generated by tools/vision/pack_native.py; multi-byte values are little-endian.",
            f"# source model directory: {model_dir}",
            f"# source config sha256: {config_sha256}",
            f"# source index sha256: {index_sha256}",
            f"# source tensors: {len(entries)} BF16; source BF16 bytes: {source_bytes}",
            "# RMSNorm weights stored as F32 (65): vision.norm.weight and vision.blocks.[0-31].norm{1,2}.weight",
            "# All other tensors, including delimiters and all Linear weights/biases, are BF16.",
            "format dsvision-weights-v1",
            f"data_file {bin_path.name}",
            f"data_bytes {pos}",
            f"data_sha256 {data_sha256}",
            f"alignment {ALIGNMENT}",
            f"tensors {len(rows)}",
            f"parameters {parameters}",
            f"tensor_bytes {tensor_bytes}",
            f"bf16_tensors {len(bf16_rows)}",
            f"bf16_bytes {bf16_bytes}",
            f"f32_tensors {len(f32_rows)}",
            f"f32_bytes {f32_bytes}",
            f"source_tensors {len(entries)}",
            f"source_bf16_bytes {source_bytes}",
            "",
            "[weights]",
            "# name offset bytes dtype rows cols shape",
        ]
        for r in rows:
            lines.append(f"{r['name']} {r['offset']} {r['bytes']} {r['dtype']} "
                         f"{r['rows']} {r['cols']} {'x'.join(str(d) for d in r['shape'])}")
        manifest_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        manifest_tmp.write_bytes(manifest_bytes)
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

        if os.name == "posix":
            os.chmod(bin_tmp, 0o644)
            os.chmod(manifest_tmp, 0o644)
        os.replace(str(bin_tmp), str(bin_path))
        os.replace(str(manifest_tmp), str(manifest_path))
    finally:
        for p in (bin_tmp, manifest_tmp):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    return {
        "model_dir": str(model_dir),
        "bin_path": str(bin_path),
        "manifest_path": str(manifest_path),
        "data_bytes": pos,
        "data_sha256": data_sha256,
        "manifest_sha256": manifest_sha256,
        "tensors": len(rows),
        "parameters": parameters,
        "source_bf16_bytes": source_bytes,
        "tensor_bytes": tensor_bytes,
        "bf16_tensors": len(bf16_rows),
        "bf16_bytes": bf16_bytes,
        "f32_tensors": len(f32_rows),
        "f32_bytes": f32_bytes,
        "config_sha256": config_sha256,
        "index_sha256": index_sha256,
    }


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pack vision.*/aligner.*/image_* tensors from a safetensors checkpoint into "
                    "a flat 256-byte-aligned binary plus plain-text manifest.")
    parser.add_argument("--model-dir", default="/models", type=Path,
                        help="checkpoint directory containing config.json, index and safetensors shards "
                             "(default: /models)")
    parser.add_argument("--out", default="vision_weights", type=Path,
                        help="output prefix; writes <out>.bin and <out>.manifest "
                             "(default: vision_weights in the current directory)")
    args = parser.parse_args(argv)
    try:
        r = pack(args.model_dir, args.out)
    except (PackError, OSError) as exc:
        print(f"pack_native.py: error: {exc}", file=sys.stderr)
        return 1

    print(f"source model dir: {r['model_dir']}")
    print(f"source config sha256: {r['config_sha256']}")
    print(f"source index sha256: {r['index_sha256']}")
    print(f"tensors: {r['tensors']} (parameters: {r['parameters']})")
    print(f"source BF16 tensors: {r['tensors']} / {r['source_bf16_bytes']} bytes")
    print(f"packed BF16 tensors: {r['bf16_tensors']} / {r['bf16_bytes']} bytes")
    print(f"packed F32 RMSNorm tensors: {r['f32_tensors']} / {r['f32_bytes']} bytes")
    print(f"packed tensor bytes: {r['tensor_bytes']} (binary with {ALIGNMENT}-byte alignment: {r['data_bytes']})")
    print(f"bin: {r['bin_path']} ({r['data_bytes']} bytes)")
    print(f"bin sha256: {r['data_sha256']}")
    print(f"manifest: {r['manifest_path']}")
    print(f"manifest sha256: {r['manifest_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
