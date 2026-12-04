# Image profiles

Use Python 3.12 on Linux or WSL with CUDA-enabled PyTorch. The upstream edit measurements used an 8 GiB RTX 4060 Ti. Available device memory at request start determines admission.

| Task | Target | DiT | Requested native allocator ceiling |
|---|---|---|---|
| Q4 or Q8 text-to-image | 512² | BF16 | 2048 MiB |
| Q4 edit, exact default | 512² | FP32 | 6144 MiB community ceiling |
| Q4 edit, experimental five-step FC1 | 512² | FP32 | 5120 MiB |
| Q4 edit, exact or experimental | 1024² or 2048² | FP32 | 6144 MiB |

For editing, supply one 512 × 512 RGB reference and a separate PNG output. Select a larger square target with `--size 1024` or `--size 2048`. The native decoder retains the community `legacy-v1` behavior. The alternate `--edit-decoder quintic-v1` is limited to 512² exact edits.

`--fc1-precision tf32_first_five` changes only the gate/value projection in solver steps 1–5. Step 6 uses exact FP32. Larger targets and the experimental policy require the full profile cap, one dense slot and 256-row FFN chunks. The CLI selects these settings. The precision comparison was measured on one upstream teapot fixture at each size. Held-out image quality and the migrated wheel's full-request performance require separate qualification.
