"""Local denoiser assets for MiniMax H3 Image."""


def denoiser_filename(denoiser: str) -> str:
    if denoiser == "q4":
        return "minimax_h3_image_pruned-Q4_K_M.gguf"
    if denoiser == "q8":
        return "minimax_h3_image_pruned-Q8_0.gguf"
    raise ValueError("Choose an H3 Image denoiser: q4 or q8")
