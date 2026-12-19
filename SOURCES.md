# External inputs and attribution

- [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68) provides the single BF16 model file and tokenizer. This repository supplies a local text decoder for the specified configuration.
- [WikiText-2 raw test set](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) and [CMRC2018 validation set](https://huggingface.co/datasets/hfl/cmrc2018/tree/137f2c45a24275fb68f6961c4d357f46288886aa/data) provide the public input texts. Dataset citations are in the manuscript. The script uses the original file digests.
- [vLLM](https://github.com/vllm-project/vllm) supplies the upstream packed Gated DeltaNet and ReplaySSM Triton kernels and their configuration. See the full paths and immutable Git object IDs in prepare_vllm.py. The local adapter changes Python imports for standalone use. Keep all source notices in any derivative distribution. No upstream source files are distributed here.
- [StateCake, section 3.3](https://arxiv.org/abs/2612.14411) motivates the local half-fold schedule. The GPU implementation in this repository is independent.
- [Related research and test protocol](PROTOCOL.md) give terminology and measurement boundaries. The included data contain timings, branch indices, counts and digests only.

- [PG-19](https://github.com/google-deepmind/pg19) supplies the transfer set. The six test file names and SHA-256 digests in pg19.py pin the exact data. This package contains no book text.
- [Chan et al., EMNLP 2025](https://aclanthology.org/2025.emnlp-main.748/) study trie sharing in KV-cache beam search. Our evaluation likewise separates decoding speed from output agreement. The state representation and time boundary differ.
- [OneLA](https://arxiv.org/abs/2609.12399) covers shared histories and projection replay for short, wide decoding. The short-log code here replays matrix updates directly.
- [TokenSpeed](https://lightseek.org/tokenspeed/design/tree-speculation) describes parent-based reconstruction of convolution windows during speculative verification.
- [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/0.20.0rc1/advanced/gpt-attention.html) documents cache indirection for beam search.
- [Bundling](https://zibada.guru/gcj/ks2020a/problems/) is a precedent for bottom-up common-prefix grouping.
