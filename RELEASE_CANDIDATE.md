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
