"""Inspect the H3 audiovisual checkpoint header and INT8 metadata on CPU."""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from pathlib import Path
from types import MappingProxyType

import torch
from safetensors import SafetensorError, safe_open

type TensorSchema = Mapping[str, tuple[tuple[int, ...], torch.dtype]]

_WEIGHT_DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
_SCALED_DTYPES = {"F8_E4M3": torch.float8_e4m3fn, "I8": torch.int8}


@dataclass(frozen=True)
class VideoProjectionRange:
    """Absolute file offset and size of a matrix or compact block."""

    offset: int
    nbytes: int
    dtype: torch.dtype = torch.float32
    weight_scale: str | None = None
    input_scale: str | None = None
    convrot_groupsize: int = 0


@dataclass(frozen=True)
class VideoCheckpointIndex:
    """Validated compact or native checkpoint with prefix-free tensor names.

    `dtype` is the hidden execution dtype, `ring_dtype` sizes storage slots.
    `block` describes the first main block. Consult `tensors` for individual
    storage dtypes and `matrices` for file ranges. Only D1 has packed `projections`.
    """

    path: Path
    source_stat: os.stat_result
    hidden: int
    inner: int
    head_dim: int
    ffn: int
    text_dim: int
    video_patch_dim: int
    audio_dim: int
    num_layers: int
    dtype: torch.dtype
    block_names: tuple[str, ...]
    boundaries: TensorSchema
    block: TensorSchema
    projections: Mapping[str, VideoProjectionRange]

    prefix: str
    native: bool
    refiner_names: tuple[str, ...]
    pdd_steps: int
    time_dim: int
    tensors: TensorSchema
    matrices: Mapping[str, Mapping[str, VideoProjectionRange]]
    ring_dtype: torch.dtype

    def validate_source(self, stat: os.stat_result) -> None:
        """Require the indexed file identity, size and content-change times."""
        original = self.source_stat
        if (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        ) != (
            original.st_dev,
            original.st_ino,
            original.st_size,
            original.st_mtime_ns,
            original.st_ctime_ns,
        ):
            raise ValueError(f"Video checkpoint changed since inspection: {self.path}")


def _convrot_groupsize(name: str, data: bytes, columns: int) -> int:
    def invalid_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON number: {value}")

    try:
        metadata = json.loads(data.decode("utf-8"), parse_constant=invalid_constant)
    except ValueError as error:
        raise ValueError(f"Invalid UTF-8 JSON in {name}") from error
    if type(metadata) is not dict:
        raise ValueError(f"Expected JSON object in {name}")
    enabled = metadata.get("convrot", False)
    if enabled is False:
        return 0
    if enabled is not True:
        raise ValueError(f"Expected boolean convrot in {name}")

    from infeream.quant.int8 import VALID_CONVROT_GROUPSIZES

    size = metadata.get("convrot_groupsize")
    if (
        type(size) is not int
        or size <= 0
        or size not in VALID_CONVROT_GROUPSIZES
        or columns % size
    ):
        raise ValueError(f"Invalid convrot_groupsize in {name} for {columns} columns")
    return size


def inspect_video_checkpoint(path: Path) -> VideoCheckpointIndex:
    """Validate a compact D1 or native ComfyUI checkpoint without reading weights."""
    path = path.resolve()
    try:
        with (
            path.open("rb") as stream,
            safe_open(path, framework="pt", device="cpu", backend="pread") as source,
        ):
            stat = os.fstat(stream.fileno())
            payload = 8 + int.from_bytes(stream.read(8), "little")
            keys = source.offset_keys()
            anchor = "video_patch_proj.weight"
            prefix = next(
                (
                    key.removesuffix(anchor)
                    for key in keys
                    if key.endswith("." + anchor)
                ),
                "",
            )
            if any(not key.startswith(prefix) for key in keys):
                raise ValueError("Inconsistent video checkpoint prefix")
            names = [key.removeprefix(prefix) for key in keys]
            fields = {
                name: (tuple(field.get_shape()), field.get_dtype())
                for name in names
                for field in (source.get_slice(prefix + name),)
            }
            # FP8 metadata remains opaque. Only INT8 projections need JSON.
            rotations: dict[str, int] = {}
            for name, (dims, storage) in fields.items():
                if storage != "I8" or len(dims) != 2 or not name.endswith(".weight"):
                    continue
                key = name.removesuffix("weight") + "comfy_quant"
                if key in fields and fields[key][1] == "U8":
                    data = source.get_tensor(prefix + key)
                    rotations[name] = _convrot_groupsize(
                        key, bytes(data.flatten().tolist()), dims[1]
                    )
    except SafetensorError as error:
        raise ValueError(
            f"Invalid video Safetensors header: {path}: {error}"
        ) from error

    def shape(name: str, rank: int) -> tuple[int, ...]:
        if name not in fields:
            raise ValueError(f"Missing video checkpoint tensor: {name}")
        dims, _ = fields[name]
        if len(dims) != rank or min(dims) <= 0:
            raise ValueError(f"Invalid video checkpoint shape for {name}: {dims}")
        return dims

    out = "blocks.0.attn.out_proj.weight"
    hidden, inner = shape(out, 2)
    (head_dim,) = shape("blocks.0.attn.q_norm.weight", 1)
    _, ffn = shape("blocks.0.mlp.fc2.weight", 2)
    _, text_dim = shape("condition_proj.weight", 2)
    _, video_patch_dim = shape("video_patch_proj.weight", 2)
    _, audio_dim = shape("audio_patch_proj.weight", 2)
    native = any(
        name.startswith(
            (
                "final_layer.norm.",
                "final_layer.adaln_proj.",
                "token_refiner.",
                "time_embedder.",
            )
        )
        for name in names
    )
    if inner % head_dim or head_dim < 96:
        raise ValueError("Invalid video attention dimensions or timestep table")
    if (video_patch_dim, audio_dim) != (96, 32):
        raise ValueError("Expected 96-wide video patches and 32-wide stereo audio rows")
    code = fields[out][1]
    compute_key = "blocks.0.norm1.weight" if native and code in _SCALED_DTYPES else out
    dtype = _WEIGHT_DTYPES.get(fields.get(compute_key, ((), ""))[1])
    if dtype is None:
        raise ValueError(f"Invalid video checkpoint dtype for {compute_key}")

    matrix_names = {
        "qkv": "attn.qkv_proj.weight",
        "o": "attn.out_proj.weight",
        "fc1": "mlp.fc1.weight",
        "fc2": "mlp.fc2.weight",
    }
    common = {
        matrix_names["qkv"]: (3 * inner, hidden),
        matrix_names["o"]: (hidden, inner),
        matrix_names["fc1"]: (2 * ffn, hidden),
        matrix_names["fc2"]: (hidden, ffn),
        "norm1.weight": (hidden,),
        "norm2.weight": (hidden,),
        "attn.q_norm.weight": (head_dim,),
        "attn.k_norm.weight": (head_dim,),
    }

    def layers(root: str) -> tuple[str, ...]:
        ids = {
            name.removeprefix(root).split(".")[0]
            for name in names
            if name.startswith(root)
        }
        return tuple(f"{root}{i}" for i in range(len(ids)))

    block_names = layers("blocks.")
    refiners = layers("token_refiner.blocks.")
    boundary_shapes: dict[str, tuple[int, ...]] = {"rope.inv_freq": (16,)}

    def affine(name: str, rows: int, cols: int) -> None:
        boundary_shapes[name + ".weight"] = (rows, cols)
        boundary_shapes[name + ".bias"] = (rows,)

    if "adaln_t_table" in fields or not native:
        grid, curve = shape("adaln_t_table", 2)
        if grid < 2:
            raise ValueError("Invalid video timestep table")
        boundary_shapes["adaln_t_table"] = (grid, curve)
    else:
        middle, freq = shape("time_embedder.proj_in.weight", 2)
        curve, _ = shape("time_embedder.proj_out.weight", 2)
        if freq % 2:
            raise ValueError("Expected even time embedding frequency width")
        affine("time_embedder.proj_in", middle, freq)
        affine("time_embedder.proj_out", curve, middle)

    steps = 1
    if native:
        steps = shape("final_layer.video_out.weight", 2)[0] // video_patch_dim
        boundary_shapes["final_layer.norm.weight"] = (hidden,)
        affine("final_layer.adaln_proj.linear", 2 * hidden, curve)
        if refiners or "token_refiner.final_norm.weight" in fields:
            boundary_shapes["token_refiner.final_norm.weight"] = (hidden,)
    affine("condition_proj", hidden, text_dim)
    affine("video_patch_proj", hidden, video_patch_dim)
    affine("audio_patch_proj", hidden, audio_dim)
    affine("final_layer.video_out", steps * video_patch_dim, hidden)
    affine("final_layer.audio_out", steps * audio_dim, hidden)
    main = {
        **common,
        "adaln_proj.linear.weight": (18 * hidden, curve),
        "adaln_proj.linear.bias": (18 * hidden,),
    }
    expected = boundary_shapes.copy()
    for layer in (*refiners, *block_names):
        specs = common if layer in refiners else main
        expected.update({f"{layer}.{key}": dims for key, dims in specs.items()})
        gate = layer + ".attn.to_gate_compress.weight"
        if native and layer in block_names and gate in fields:
            expected[gate] = (inner, hidden)
    storage_types: dict[str, torch.dtype] = {}
    scales: dict[str, tuple[str, str | None]] = {}
    if native:
        for layer in (*refiners, *block_names):
            for suffix in matrix_names.values():
                name = f"{layer}.{suffix}"
                if name not in fields or fields[name][1] not in _SCALED_DTYPES:
                    continue
                storage_types[name] = _SCALED_DTYPES[fields[name][1]]
                root = name.removesuffix("weight")
                weight, activation = root + "weight_scale", root + "input_scale"
                for key in (weight, activation):
                    if key == activation and key not in fields:
                        continue
                    shapes = {(), (1,)}
                    if key == weight and storage_types[name] == torch.int8:
                        shapes.add((expected[name][0],))
                        shapes.add((expected[name][0], 1))
                    if (
                        key not in fields
                        or fields[key][1] != "F32"
                        or fields[key][0] not in shapes
                    ):
                        raise ValueError(f"Invalid FP32 video scale: {key}")
                    expected[key] = fields[key][0]
                scales[name] = (weight, activation if activation in fields else None)
                metadata = root + "comfy_quant"
                if metadata in fields:
                    if fields[metadata][1] != "U8":
                        raise ValueError(f"Expected U8 video metadata: {metadata}")
                    expected[metadata] = fields[metadata][0]
                    storage_types[metadata] = torch.uint8

    if expected.keys() != fields.keys():
        missing = sorted(expected.keys() - fields.keys())
        extra = sorted(fields.keys() - expected.keys())
        raise ValueError(
            f"Video checkpoint tensors differ: missing={missing}, extra={extra}"
        )

    offsets = {}
    tensors = {}
    for name in names:
        dims = expected[name]
        actual, storage = fields[name]
        tensor_dtype = storage_types.get(name) or _WEIGHT_DTYPES.get(storage)
        fixed = name in ("rope.inv_freq", "adaln_t_table")
        if (
            actual != dims
            or tensor_dtype is None
            or (fixed and storage != "F32")
            or (not native and not fixed and storage != code)
        ):
            raise ValueError(
                f"Incompatible video shape or dtype for {name}: expected {dims}, got {fields[name]}"
            )
        tensors[name] = (dims, tensor_dtype)
        nbytes = prod(dims) * tensor_dtype.itemsize
        offsets[name] = VideoProjectionRange(
            payload,
            nbytes,
            tensor_dtype,
            *scales.get(name, (None, None)),
            convrot_groupsize=rotations.get(name, 0),
        )
        payload += nbytes
    # Safetensors already validated gap-free coverage. The ordered tensor sizes
    # above therefore recover offsets without parsing a second copy of the header.
    if payload != stat.st_size:
        raise ValueError("Video checkpoint size differs from its indexed payload")

    ranges = {}
    by_layer = {}
    ring_dtype = storage_types.get(out, dtype)
    for layer in (*refiners, *block_names):
        by_layer[layer] = MappingProxyType(
            {key: offsets[f"{layer}.{name}"] for key, name in matrix_names.items()}
        )
        if native:
            for name in matrix_names.values():
                storage_dtype = tensors[f"{layer}.{name}"][1]
                if storage_dtype.itemsize > ring_dtype.itemsize:
                    ring_dtype = storage_dtype
            continue
        matrices = list(by_layer[layer].values())
        start = end = matrices[0].offset
        for matrix in matrices:
            if matrix.offset != end:
                raise ValueError(
                    f"Noncontiguous or out-of-order projections for {layer}"
                )
            end += matrix.nbytes
        ranges[layer] = VideoProjectionRange(start, end - start, dtype)

    # Size for main INT8 blocks. Wider text refiners stream in row slices.
    if native and all(
        matrix.dtype == torch.int8
        for layer in block_names
        for matrix in by_layer[layer].values()
    ):
        ring_dtype = torch.int8

    index = VideoCheckpointIndex(
        path=path,
        source_stat=stat,
        hidden=hidden,
        inner=inner,
        head_dim=head_dim,
        ffn=ffn,
        text_dim=text_dim,
        video_patch_dim=video_patch_dim,
        audio_dim=audio_dim,
        num_layers=len(block_names),
        dtype=dtype,
        block_names=block_names,
        boundaries=MappingProxyType({key: tensors[key] for key in boundary_shapes}),
        block=MappingProxyType({key: tensors["blocks.0." + key] for key in main}),
        projections=MappingProxyType(ranges),
        prefix=prefix,
        native=native,
        refiner_names=refiners,
        pdd_steps=steps,
        time_dim=curve,
        tensors=MappingProxyType(tensors),
        matrices=MappingProxyType(by_layer),
        ring_dtype=ring_dtype,
    )
    index.validate_source(path.stat())
    return index
