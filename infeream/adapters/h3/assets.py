"""Local H3 Image Q4 denoiser filename."""

def denoiser_filename(denoiser: str) -> str:
    if denoiser != "q4":
        raise ValueError("This preview requires the H3 Image Q4 denoiser")
    return "minimax_h3_image_pruned-Q4_K_M.gguf"
