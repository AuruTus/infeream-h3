"""Identify the running package and local pack for request receipts."""

import hashlib
from pathlib import Path
from infeream.adapters.h3.assets import denoiser_filename


def runtime_digest() -> str:
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in sorted((root / "infeream").rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def local_pack_identity(pack: Path, denoiser: str = "q4") -> str:
    """Bind a trusted installed pack to local file identities, sizes and change times."""
    files = (
        "dit/" + denoiser_filename(denoiser),
        "text/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        "image/vae/diffusion_pytorch_model.safetensors",
        "image/tokenizer/tokenizer.json",
        "image/text_encoder/config.json",
        "image/vae_diffusers/config.json",
    )
    digest = hashlib.sha256()
    for name in files:
        stat = (pack / name).stat()
        digest.update(
            f"{name}:{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_ctime_ns}\n".encode()
        )
    return digest.hexdigest()
