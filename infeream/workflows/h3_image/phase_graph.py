"""Typed request-phase dependencies for text and reference-conditioned H3 images."""

from collections.abc import Callable

import torch

from infeream.adapters.h3.request_phases import EDIT_PHASES, TEXT_PHASES
from infeream.pipeline import Pipeline, Stage, TensorSpec
from infeream.runtime.pipeline import CompiledPipeline


class _RequestPhase(torch.nn.Module):
    """Bind one request-scoped, measured operation to its pipeline ports."""

    def __init__(
        self, operation: Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]
    ):
        super().__init__()
        self.operation = operation

    def forward(self, *args: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return self.operation(*args)


def _run_phase_dag(
    tokens: torch.Tensor,
    noise: torch.Tensor,
    encode: Callable[[torch.Tensor], torch.Tensor],
    sample: Callable[..., torch.Tensor],
    decode: Callable[[torch.Tensor], torch.Tensor],
    *,
    reference_count: int = 0,
    encode_references: Callable[[], tuple[torch.Tensor, ...]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoding, sampling, decoding = TEXT_PHASES
    ids = TensorSpec("tokens", (1, "T"), torch.long, "ordered prompt IDs")
    features = TensorSpec("features", (1, "T", "D"), torch.float32, "Qwen conditioning")
    latent_shape = (1, 24, "H", "W")
    initial = TensorSpec(
        "noise", latent_shape, torch.float32, "initial normalized noise"
    )
    latent = TensorSpec("latents", latent_shape, torch.float32, "normalized latents")
    rgb = TensorSpec("pixels", (1, 3, "Y", "X"), torch.float32, "decoded RGB")
    graph = Pipeline((ids, initial))
    graph.add_stage(Stage(encoding, _RequestPhase(encode), (ids,), (features,)))
    refs = tuple(
        TensorSpec(
            f"reference_{i}",
            (1, 24, f"H{i}", f"W{i}"),
            torch.float32,
            "clean reference latent",
        )
        for i in range(reference_count)
    )
    if refs:
        if encode_references is None:
            raise ValueError("Missing reference encoder")
        graph.add_stage(
            Stage("reference_vae", _RequestPhase(encode_references), (), refs)
        )
        graph.add_dependency(encoding, "reference_vae")
    graph.add_stage(
        Stage(sampling, _RequestPhase(sample), (features, initial, *refs), (latent,))
    )
    for ref in refs:
        graph.add_tensor_dependency("reference_vae", ref.name, sampling, ref.name)
    graph.add_stage(Stage(decoding, _RequestPhase(decode), (latent,), (rgb,)))
    graph.bind_input("tokens", encoding, "tokens")
    graph.bind_input("noise", sampling, "noise")
    graph.add_tensor_dependency(encoding, "features", sampling, "features")
    graph.add_tensor_dependency(sampling, "latents", decoding, "latents")
    runner = CompiledPipeline(
        graph, outputs=((sampling, "latents"), (decoding, "pixels"))
    )
    latents, pixels = runner.run({"tokens": tokens, "noise": noise})
    assert latents is not None and pixels is not None
    return latents, pixels


def run_edit_phase_dag(rgb, noise, condition, encode_reference, sample, decode):
    """Feed both reference representations to the same target-only solver."""
    conditioning, reference_encoding, sampling, decoding = EDIT_PHASES
    source = TensorSpec("reference", (1, 3, "R", "S"), torch.float32, "source RGB")
    features = TensorSpec(
        "features", (1, "T", "D"), torch.float32, "multimodal Qwen residual"
    )
    visual = TensorSpec("visual_tokens", (1, "T"), torch.bool, "modality tags")
    ref = TensorSpec(
        "reference_latent", (1, 24, "U", "V"), torch.float32, "augmented reference"
    )
    initial = TensorSpec("noise", (1, 24, "H", "W"), torch.float32, "target noise")
    target = TensorSpec("latents", initial.shape, torch.float32, "generated target")
    pixels = TensorSpec("pixels", (1, 3, "Y", "X"), torch.float32, "decoded target")
    graph = Pipeline((source, initial))
    graph.add_stage(
        Stage(conditioning, _RequestPhase(condition), (source,), (features, visual))
    )
    graph.add_stage(
        Stage(reference_encoding, _RequestPhase(encode_reference), (source,), (ref,))
    )
    graph.add_stage(
        Stage(
            sampling, _RequestPhase(sample), (features, initial, ref, visual), (target,)
        )
    )
    graph.add_stage(Stage(decoding, _RequestPhase(decode), (target,), (pixels,)))
    graph.bind_input("reference", conditioning, "reference")
    graph.bind_input("reference", reference_encoding, "reference")
    graph.bind_input("noise", sampling, "noise")
    for producer, port in (
        (conditioning, "features"),
        (conditioning, "visual_tokens"),
        (reference_encoding, "reference_latent"),
    ):
        graph.add_tensor_dependency(producer, port, sampling, port)
    graph.add_tensor_dependency(sampling, "latents", decoding, "latents")
    runner = CompiledPipeline(
        graph, outputs=((sampling, "latents"), (decoding, "pixels"))
    )
    return runner.run({"reference": rgb, "noise": noise})
