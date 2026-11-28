# Developer preview review

Infeream H3 packages the MiniMax H3 family with H3 Image as its first model integration. The ordinary Qwen encoder and tile decoder implement the initial image contract. Each render uses a caller-provided pack and runs on one GPU.

| Review gate | Evidence to check |
| --- | --- |
| Source and licensing | Match the product source to the recorded revisions and resolve the outstanding project and H3 redistribution questions. [Source provenance](SOURCE_PROVENANCE.md) · [Notices](NOTICE) |
| Archive contents | Inspect the sdist and wheel for their declared source and notices, and exclude model files, private data and research artifacts. |
| Installed package | Build the wheel from the sdist, install it outside the checkout, then run the CPU suite and CLI help from that environment. |
| GPU controls | Use the tested device to generate the red boat and then use its PNG as input for the monochrome edit. Run the separate Q8 teapot control against its own Q8 oracle. Check same-checkpoint RGB, request phases, cap outcome and peak reserved memory. |
| Publication | The maintainer reviews the evidence and redistribution rights before configuring a remote or publishing an artifact. |

For a change to the default decoder, review the effect on published pixels and approve new edit goldens separately. The numerical caveat on the held-out boat remains part of the preview's capability statement. [Supported features](SUPPORTED_FEATURES.md)

## Installed family build, 28 November 2026

The reviewed archives are from product commit `cc402c9b5f7984ff4e6986af170b123d980d5b8c`, extracted from research source `f34d5e9e4aa26f080aa6ec8b259410adade09745`. This report was added after qualification to identify the exact tested artifacts.

| Artifact | SHA-256 |
| --- | --- |
| `infeream_h3-0.1.0-py3-none-any.whl` | `e9b295a45b9c77fd334b22a48ba0c670903effd38ae1ca318bd06310ccb77e2f` |
| `infeream_h3-0.1.0.tar.gz` | `c08805c8fd659a07eb318652940ce3855c0cad0e5cbe6f80bb820b53f471311d` |

The wheel was built from the sdist and installed in a fresh environment outside both checkouts. The installation reused the pre-provisioned dependency stack offline. Python imported all 64 modules from the installed product and neither checkout appeared on its import path. Resolving the full dependency stack from a public package index was outside this check. The CPU suite passed 17 tests with four opt-in skips. Both separately selected synthetic CUDA tests passed. Both entry points returned help from the installed wheel.

The three trained commands ran sequentially on one RTX 4060 Ti 8 GiB. Each published a 512 × 512 PNG whose decoded RGB bytes matched the reference for its own task and denoiser. These are individual command-wall observations on different requests.

| Installed CLI control | Wall seconds | Enforced cap | Peak reserved |
| --- | ---: | ---: | ---: |
| Q4 text to image, red boat | 49.27 | 2048 MiB | 1614 MiB |
| Q4 edit of that boat, monochrome | 132.42 | 6144 MiB | 2112 MiB |
| Q8 text to image, red teapot | 82.30 | 2048 MiB | 1614 MiB |

Every control recorded zero allocator retries and OOMs. Installed refusal probes for Q8 editing, repeated reference input and an unknown denoiser each preserved the existing destination. H3-specific licensing and project redistribution rights remain open for maintainer review. [Source provenance](SOURCE_PROVENANCE.md)

## Pack diagnostics follow-up, 28 November 2026

The release candidate built from `c7f9dc9045a2179970716f2c8fb8fdccc175de2a` identifies a missing selected denoiser before setting up CUDA. The wheel was built from the sdist and installed outside both checkouts with the pre-provisioned dependencies. Both console help commands passed. The CPU suite passed 19 tests with four opt-in skips, and the two separately selected synthetic CUDA tests passed.

| Archive | SHA-256 |
| --- | --- |
| Wheel | `da22a37794668ac301f6fc01daed8bfdb563814652d187294ba6e3ee51d427ed` |
| Source distribution | `cb989519ebe6de2a6186bdccc4c9bd52e6133388bb2b2a30c58e28fe3e91cd81` |

All three trained 512 × 512 commands ran sequentially on the RTX 4060 Ti 8 GiB. Both text-to-image outputs matched their same-checkpoint direct CPU-unpack reference pixel for pixel. The monochrome edit matched the archived native edit pixel for pixel. Its component-level differences with the independent stock engine are documented in the capability matrix. [Supported features and numerical limits](SUPPORTED_FEATURES.md)

| Control | Wall time | Enforced cap | Peak reserved |
| --- | ---: | ---: | ---: |
| Q4 red boat | 51.63 s | 2048 MiB | 1614 MiB |
| Q4 monochrome boat edit | 137.97 s | 6144 MiB | 2112 MiB |
| Q8 red teapot | 83.75 s | 2048 MiB | 1614 MiB |

Each command recorded zero allocator retries and OOMs. These are single-run observations. Redistribution rights and publication remain maintainer decisions.

## Installed edit-decoder controls, 28 November 2026

Preview source `1caf1e2aece0ce3219a9f2c5900f1275806d5135` adds
`--edit-decoder quintic-v1` for a single 512×512 Q4 reference. Omitting
the option selects `legacy-v1`. The wheel was built from the source
distribution and installed outside the checkout. All 66 installed Python
modules matched both the wheel and the source revision byte for byte.

| Artifact | SHA-256 |
| --- | --- |
| Wheel | `5930e9333e9a2a63497621e974db92c74630905910d6583fb2a3add746c3d259` |
| Source distribution | `5a993f8f18c53f7d81eb9e3f3f2583a9ad6f9126c3ec4271cc0858e4b01305b7` |

The installed CPU suite passed 26 tests with four opt-in skips. Twelve trained
CLI commands ran serially on the RTX 4060 Ti 8 GiB. Both decoder choices passed
the foreground and scene checks for the teapot in both orientations, the boat,
and the bicycle in both orientations. The five legacy images matched their
published native controls pixel for pixel. The five quintic images matched the
versioned RGB8 goldens from independent CPU assembly. Q4 and Q8 text generation
matched each denoiser's own direct CPU-unpack reference.

| 512×512 workload | Full renders | Enforced cap | Peak reserved | Pinned pool reserved |
| --- | ---: | ---: | ---: | ---: |
| Q4 and Q8 text generation | 2 | 2048 MiB | 1614 MiB | 15,061,313 bytes |
| Q4 single-reference edits with both decoders | 10 | 6144 MiB | 2112 MiB | 15,069,505 bytes |

All twelve runs recorded zero allocator retries and OOMs. These controls
qualify the listed images and edit-decoder choices. Numerical limitations
of conditioning on other inputs are described in the [capability matrix](SUPPORTED_FEATURES.md).

Both synthetic CUDA tests passed. In a separate trained decoder check, an
injected infinity in the fifth tile caused the request to fail before
publication. The prior PNG survived byte for byte and the failed request left
no diagnostics. A retry in the same session reproduced all 786,432 RGB8
channel values from an independent CPU assembly of the nine actual retry
tiles. It also matched the original teapot quintic golden. This decoder check
replayed the archived final latent and reserved 1586 MiB under a 6144 MiB cap.
