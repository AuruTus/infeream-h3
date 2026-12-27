"""Validate native BF16 or mixed INT8 H3 Image checkpoints before slot allocation."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType

import torch
from safetensors import SafetensorError, safe_open

from infeream.adapters.h3.assets import InvalidImageCheckpoint
from infeream.module.denoisers.image import ImageConfig
from infeream.quant.int8 import VALID_CONVROT_GROUPSIZES

type TensorSchema = dict[str, tuple[tuple[int, ...], torch.dtype]]

MAIN_BLOCK_PROJECTIONS: tuple[str, ...] = (
    "attn.qkv_proj",
    "attn.out_proj",
    "mlp.fc1",
    "mlp.fc2",
)


@dataclass(frozen=True)
class ImageProjectionQuant:
    """Per-projection storage and quantization metadata for one main block.

    ``weight_scale`` is the block-local tensor key (e.g.
    ``"attn.qkv_proj.weight_scale"``) when ``dtype == torch.int8``.
    """

    dtype: torch.dtype
    weight_scale: str | None = None
    convrot_groupsize: int = 0

    @property
    def is_int8(self) -> bool:
        """Return True when this projection stores INT8 weights."""
        return self.dtype == torch.int8


@dataclass(frozen=True)
class PrunedImageIndex:
    config: ImageConfig
    sigmas: tuple[float, ...]
    block: TensorSchema
    refiner: TensorSchema
    boundaries: TensorSchema
    block_quant: Mapping[str, Mapping[str, ImageProjectionQuant]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    blocks: Mapping[str, TensorSchema] = field(
        default_factory=lambda: MappingProxyType({})
    )

    @property
    def block_names(self) -> tuple[str, ...]:
        """Ordered checkpoint visits shared by admission and the sampler."""
        return tuple(f"blocks.{i}" for i in range(self.config.num_layers))

    @property
    def is_int8(self) -> bool:
        """Return True when at least one main-block projection is INT8."""
        if self.block_quant:
            return any(
                quant.is_int8
                for projections in self.block_quant.values()
                for quant in projections.values()
            )
        return any(dtype == torch.int8 for _, dtype in self.block.values())

    @property
    def precision(self) -> str:
        """Summarize main-block projection storage precision: bf16, int8, or mixed."""
        if not self.block_quant:
            return "int8" if self.is_int8 else "bf16"
        dtypes = {
            quant.dtype
            for projections in self.block_quant.values()
            for quant in projections.values()
        }
        if dtypes == {torch.int8}:
            return "int8"
        if dtypes == {torch.bfloat16}:
            return "bf16"
        return "mixed"

    @property
    def has_uniform_blocks(self) -> bool:
        """Return True when every main block shares the exact same TensorSchema."""
        if not self.blocks:
            return True
        return all(schema == self.block for schema in self.blocks.values())


def _parse_comfy_quant(name: str, data: bytes, columns: int) -> int:
    def invalid_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON number in {name}: {value}")

    try:
        metadata = json.loads(data.decode("utf-8"), parse_constant=invalid_constant)
    except ValueError as error:
        raise ValueError(f"Invalid UTF-8 JSON in {name}") from error
    if type(metadata) is not dict:
        raise ValueError(f"Expected JSON object in {name}")
    enabled = metadata.get("convrot", False)
    if type(enabled) is not bool:
        raise ValueError(f"Expected boolean convrot in {name}")
    if not enabled:
        size = metadata.get("convrot_groupsize", 0)
        if type(size) is not int or size != 0:
            raise ValueError(
                f"Expected zero convrot_groupsize when convrot is false in {name}"
            )
        return 0
    size = metadata.get("convrot_groupsize")
    if (
        type(size) is not int
        or size <= 0
        or size not in VALID_CONVROT_GROUPSIZES
        or columns % size
    ):
        raise ValueError(f"Invalid convrot_groupsize in {name} for {columns} columns")
    return size


def inspect_image_checkpoint(path: Path) -> PrunedImageIndex:
    """Check full tensor coverage, per-name shapes, dtype and quantization metadata."""
    try:
        return _inspect_image_checkpoint(path)
    except (SafetensorError, KeyError, TypeError, RecursionError, ValueError) as exc:
        raise InvalidImageCheckpoint(
            f"Invalid H3 Image checkpoint {path}: {exc}"
        ) from exc


def _inspect_image_checkpoint(path: Path) -> PrunedImageIndex:
    with safe_open(path, framework="pt", device="cpu", backend="pread") as source:

        def shape(name: str) -> tuple[int, ...]:
            return tuple(source.get_slice(name).get_shape())

        names = set(source.keys())
        hidden, inner = shape("blocks.0.attn.out_proj.weight")
        (head_dim,) = shape("blocks.0.attn.q_norm.weight")
        _, ffn = shape("blocks.0.mlp.fc2.weight")
        grid, curve = shape("adaln_t_table")
        _, patch = shape("video_patch_proj.weight")
        _, text = shape("condition_proj.weight")
        (freq,) = shape("rope.inv_freq")
        config = json.loads((source.metadata() or {})["config"])
        if not isinstance(config, dict) or not isinstance(config["transformer"], dict):
            raise TypeError("Expected config.transformer to be a JSON object")
        meta = config["transformer"]
        heads = meta["pdd_steps"]
        schedule = meta["pdd_sigmas"]
        if (
            type(heads) is not int
            or not isinstance(schedule, list)
            or any(type(value) not in (float, int) for value in schedule)
        ):
            raise TypeError("Expected integer pdd_steps and a numeric pdd_sigmas array")
        sigmas = tuple(schedule)
        nblocks = len({k.split(".")[1] for k in names if k.startswith("blocks.")})
        refiners = len(
            {k.split(".")[2] for k in names if k.startswith("token_refiner.blocks.")}
        )
        if (nblocks, refiners, heads) != (50, 2, 6) or len(sigmas) != heads + 1:
            raise ValueError("Expected the released six-step H3 Image model")
        if (
            min(hidden, inner, head_dim, ffn, curve, patch, text, freq) <= 0
            or grid < 2
            or inner % head_dim
            or freq * 6 > head_dim
            or patch % 4
        ):
            raise ValueError("Inconsistent H3 Image dimensions")
        if (
            sigmas[0] != 1
            or sigmas[-1] != 0
            or any(not a > b for a, b in pairwise(sigmas))
        ):
            raise ValueError("Invalid trained PDD sigma schedule")
        bf, half, fp = torch.bfloat16, torch.float16, torch.float32
        projection_shapes: dict[str, tuple[int, int]] = {
            "attn.qkv_proj": (3 * inner, hidden),
            "attn.out_proj": (hidden, inner),
            "mlp.fc1": (2 * ffn, hidden),
            "mlp.fc2": (hidden, ffn),
        }
        common_non_proj: TensorSchema = {
            "norm1.weight": ((hidden,), bf),
            "norm2.weight": ((hidden,), bf),
            "attn.q_norm.weight": ((head_dim,), bf),
            "attn.k_norm.weight": ((head_dim,), bf),
        }
        refiner: TensorSchema = {
            **common_non_proj,
            **{
                f"{proj}.weight": (dims, bf) for proj, dims in projection_shapes.items()
            },
        }
        attn_config = "attn.comfy_attention.config"
        config_shape = shape(f"blocks.0.{attn_config}")
        if len(config_shape) != 1 or not 0 < config_shape[0] <= 4096:
            raise ValueError("Invalid attention configuration extent")
        block_base: TensorSchema = {
            **common_non_proj,
            "adaln_proj.linear.weight": ((18 * hidden, curve), half),
            "adaln_proj.linear.bias": ((18 * hidden,), bf),
            attn_config: (config_shape, torch.uint8),
        }
        boundaries: TensorSchema = {
            "adaln_t_table": ((grid, curve), fp),
            "rope.inv_freq": ((freq,), fp),
            "condition_proj.weight": ((hidden, text), bf),
            "condition_proj.bias": ((hidden,), bf),
            "token_refiner.final_norm.weight": ((hidden,), bf),
            "video_patch_proj.weight": ((hidden, patch), fp),
            "video_patch_proj.bias": ((hidden,), fp),
            "final_layer.adaln_proj.linear.weight": ((2 * hidden, curve), half),
            "final_layer.adaln_proj.linear.bias": ((2 * hidden,), bf),
            "final_layer.norm.weight": ((hidden,), bf),
            "final_layer.video_out.weight": ((heads * patch, hidden), fp),
            "final_layer.video_out.bias": ((heads * patch,), fp),
        }
        expected: TensorSchema = dict(boundaries)
        for i in range(refiners):
            expected.update(
                {f"token_refiner.blocks.{i}.{k}": v for k, v in refiner.items()}
            )

        per_block_schemas: dict[str, TensorSchema] = {}
        per_block_quant: dict[str, Mapping[str, ImageProjectionQuant]] = {}
        for i in range(nblocks):
            block_name = f"blocks.{i}"
            block_schema: TensorSchema = dict(block_base)
            proj_quant: dict[str, ImageProjectionQuant] = {}
            for proj in MAIN_BLOCK_PROJECTIONS:
                out_rows, in_cols = projection_shapes[proj]
                weight_key = f"{block_name}.{proj}.weight"
                if weight_key not in names:
                    raise ValueError(f"Missing H3 Image tensor: {weight_key}")
                weight_slice = source.get_slice(weight_key)
                weight_code = weight_slice.get_dtype()
                if weight_code == "BF16":
                    block_schema[f"{proj}.weight"] = ((out_rows, in_cols), bf)
                    proj_quant[proj] = ImageProjectionQuant(dtype=bf)
                elif weight_code == "I8":
                    block_schema[f"{proj}.weight"] = ((out_rows, in_cols), torch.int8)
                    scale_suffix = f"{proj}.weight_scale"
                    scale_key = f"{block_name}.{scale_suffix}"
                    if scale_key not in names:
                        raise ValueError(
                            f"Missing INT8 weight_scale tensor: {scale_key}"
                        )
                    scale_slice = source.get_slice(scale_key)
                    scale_shape = tuple(scale_slice.get_shape())
                    if scale_slice.get_dtype() != "F32" or scale_shape not in {
                        (),
                        (1,),
                        (out_rows,),
                        (out_rows, 1),
                    }:
                        raise ValueError(
                            f"Invalid FP32 weight_scale for {scale_key}: "
                            f"shape={scale_shape}, dtype={scale_slice.get_dtype()}"
                        )
                    block_schema[scale_suffix] = (scale_shape, fp)
                    cq_suffix = f"{proj}.comfy_quant"
                    cq_key = f"{block_name}.{cq_suffix}"
                    groupsize = 0
                    if cq_key in names:
                        cq_slice = source.get_slice(cq_key)
                        cq_shape = tuple(cq_slice.get_shape())
                        if (
                            cq_slice.get_dtype() != "U8"
                            or len(cq_shape) != 1
                            or not 0 < cq_shape[0] <= 4096
                        ):
                            raise ValueError(f"Invalid U8 comfy_quant tensor: {cq_key}")
                        cq_data = source.get_tensor(cq_key).numpy().tobytes()
                        groupsize = _parse_comfy_quant(cq_key, cq_data, in_cols)
                        block_schema[cq_suffix] = (cq_shape, torch.uint8)
                    proj_quant[proj] = ImageProjectionQuant(
                        dtype=torch.int8,
                        weight_scale=scale_suffix,
                        convrot_groupsize=groupsize,
                    )
                else:
                    raise ValueError(f"Incompatible H3 shape or dtype for {weight_key}")
            per_block_schemas[block_name] = block_schema
            per_block_quant[block_name] = MappingProxyType(proj_quant)
            expected.update({f"{block_name}.{k}": v for k, v in block_schema.items()})

        if expected.keys() != names:
            raise ValueError("Incomplete or unknown H3 Image tensors")
        codes = {
            bf: "BF16",
            half: "F16",
            fp: "F32",
            torch.uint8: "U8",
            torch.int8: "I8",
        }
        for key, (dims, dtype) in expected.items():
            field_slice = source.get_slice(key)
            if (
                tuple(field_slice.get_shape()) != dims
                or field_slice.get_dtype() != codes[dtype]
            ):
                raise ValueError(f"Incompatible H3 shape or dtype for {key}")
        for i in range(nblocks):
            config = json.loads(
                source.get_tensor(f"blocks.{i}.{attn_config}").numpy().tobytes()
            )
            if config != [{"attention": "comfy_kitchen_int8"}]:
                raise ValueError(f"Unsupported attention preference in block {i}")
    return PrunedImageIndex(
        ImageConfig(
            hidden_size=hidden,
            num_attention_heads=inner // head_dim,
            attention_head_dim=head_dim,
            ffn_dim=ffn,
            time_embed_dim=curve,
            num_layers=nblocks,
            num_refiner_layers=refiners,
            in_channels=patch // 4,
            text_dim=text,
            num_pdd_heads=heads,
            rope_freq_dim=freq,
        ),
        sigmas,
        per_block_schemas["blocks.0"],
        refiner,
        boundaries,
        block_quant=MappingProxyType(per_block_quant),
        blocks=MappingProxyType(per_block_schemas),
    )
