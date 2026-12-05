# Image profiles

Use Python 3.12 on Linux or WSL with CUDA-enabled PyTorch. The upstream edit measurements used an 8 GiB RTX 4060 Ti. Available device memory at request start determines admission.

| Task | Target | DiT | Requested native allocator ceiling |
|---|---|---|---|
| Q4 or Q8 text-to-image | 512² | BF16 | 2048 MiB |
| Q4 edit, exact default | 512² | FP32 | 6144 MiB community ceiling |
| Q4 edit, experimental five-step FC1 | 512² | FP32 | 5120 MiB |
| Q4 edit, exact or experimental | 1024² or 2048² | FP32 | 6144 MiB |

For editing, supply one 512 × 512 RGB reference and a separate PNG output. Select a larger square target by setting both `request.width` and `request.height` to 1024 or 2048. The native decoder retains the community `legacy-v1` behavior. The alternate `policy.decoder = "quintic-v1"` is limited to 512² exact edits.

`--fc1-precision tf32_first_five` changes only the gate/value projection in solver steps 1–5. Step 6 uses exact FP32. Larger targets and the experimental policy require the full profile cap, one dense slot and 256-row FFN chunks. Use the edit manifest in the quickstart and select the cap shown above.

## Installed-wheel qualification

On an RTX 4060 Ti (8 GiB), the wheel built from `8dd74eaa` reproduced the archived decoded RGB hashes for all ten trained requests: Q4 and Q8 text generation, both 512² boat edit decoders, and exact and five-step teapot edits at 512², 1024² and 2048². All ten completed with zero allocator retries and zero OOMs. The teapot edits peaked at 2112, 2338 and 3030 MiB reserved respectively, identical across the two precision policies. Qualification covers these fixtures. Quality on other inputs and repeatable end-to-end speedup remain open.

An external workflow adapter can use `infeream.api.plan` and `infeream.api.execute` with the profiles above. Keep allocator admission, sampler execution and PNG publication in the installed runtime. Capped requests require a fresh CUDA allocator, so an application that already owns a CUDA context should launch the community CLI in a fresh process.
