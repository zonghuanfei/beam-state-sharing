# Shared checkpoints and prefix pairing for recurrent beam search

This research prototype implements two scheduling decisions for the Gated DeltaNet (GDN) layers of a fixed-width beam decoder. Keep one checkpoint for each existing half-window cohort, write it as far as the cohort shares a single history, then let two readers reuse the checkpoint and their common replay prefix. Matching stops at the write boundary on a refresh step. No model training or approximate state merging is involved.

The analysis concerns logical operations at a fixed checkpoint budget. A pair can share one load and some, but not necessarily all, of its replay. Packing partners by common history saves extra replay even when the number of loads stays unchanged. The measurements show what carries through to full-model step time.

[Paper (PDF)](paper/paper.pdf) · [LaTeX](paper/paper.tex) · [Chinese reading version](paper/manuscript.zh.md) · [Word](paper/beam-state-sharing.zh.docx) · [Mathematical note](THEORY.zh.md) · [Protocol](PROTOCOL.md) · [Per-run data](results/) · [Lean lemmas](Frontier.lean)

## Full-model beam decoding

Qwen3.5-0.8B on one RTX 4070 Laptop GPU. Each measurement advances a single request for 24 steps after prefill and initial expansion. Each method selects its own beams. Time is in milliseconds. Positive percentage gains indicate more beam steps per second.

| Input | Prefix | Width | Direct | Joint | Rate gain vs direct | vs dedicated half-fold | vs same kernel, both off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WikiText / CMRC | 32 | 8 | 261.22 | 246.33 | +6.05% | +2.41% | +2.57% |
| WikiText / CMRC | 32 | 16 | 306.81 | 281.01 | +9.18% | +0.14% | +1.33% |
| WikiText / CMRC | 32 | 32 | 396.24 | 332.82 | +19.05% | +3.92% | +2.12% |
| PG-19 | 512 | 16 | 424.99 | 396.89 | +7.08% | +0.45% | +0.57% |

Direct writeback is a full-state reference. Gains over it include deferring state writes. The last column isolates the two policies within the joint kernel. The dedicated and joint log paths are close at width 16. On PG-19 a second timing of the dedicated path reverses the small difference. Peak PyTorch allocation above model weights on the first PG-19 prompt is 619.88 MiB for direct writeback and 661.88 MiB for all local log paths.

## Scheduling effects and integrations

Qwen3.5-0.8B, one RTX 4070 Laptop GPU, BF16 projections, FP32 recurrent state. Six development inputs, 32 input tokens, 24 fixed-length steps, four order-balanced repetitions per input. Reported values are percent changes in **beam steps per second**. Positive is faster. The first two columns include steps 1 through 24 with autonomous selection. The last three columns cover steps 9 through 24 with autonomous selection for the ablation and fixed branches for ReplaySSM.

| Beam width | Whole vs direct | Whole vs half-fold | Steady vs both off | Steady vs adjacent + advanced | Fixed vs ReplaySSM integration |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | +6.05% | +2.41% | +0.57% | +0.59% | +2.76% |
| 16 | +9.18% | +0.14% | +3.41% | +0.43% | +6.48% |
| 32 | +19.05% | +3.92% | +4.48% | +2.58% | +16.60% |

The joint variant is p43. The dedicated half-fold control (f44) and the within-kernel control (p40) use the same logical rule in different kernels. The nearest control for the partner selection alone is p44, which also advances checkpoints. At width 32 the joint method reduces logical checkpoint reads from 3,072 to 1,756 and replayed updates from 19,968 to 10,863 per recurrent layer over the six measured steady windows, with 264 checkpoint writes in both cases. State buffers occupy 723,799,416 bytes in each local log-based variant at this width. These counters exclude model weights and activations. They do not measure physical memory traffic or peak device memory.

All tested local CUDA variants agree on ordered beam choices and final logits. The vLLM kernel integrations produce small numerical differences, e.g. 4,562 of 4,608 selected pairs agree for each at width 32 on fixed inputs. The integration comparison includes branch copies, normalization, gates and implementation differences. It cannot isolate the proposed policy. The local half-fold control uses a schedule described in StateCake with forward replay. No complete StateCake or vLLM server was benchmarked. Small changes can be comparable to repeat timings. There is no claim of general acceleration across hardware, long sequences or answer quality.

## Reproduce the tables without a GPU

Run commands from the repository root. Python 3.10 or newer suffices for the CPU scripts. The last check needs Lean 4.36.0 and Std.

~~~sh
python summarize.py
python counts.py
python summarize_pg19.py
python check_identity.py
lean Frontier.lean
~~~

The summary checks for missing or reordered runs, matched paths, equality for local methods, state sizes and recomputed logical counts. It regenerates times.csv, effects.csv and checks.csv in results/. Raw CSV fields ending in _ms are durations of an entire window. The summary divides by the number of steps. The JSONL files store branch indices and checks, without source text or weights. The Lean file covers seven lemmas under the stated tree assumptions. The CPU check compares 16,800 small instances with exhaustive matching.

## Reproduce on an NVIDIA GPU

The measured platform used Ubuntu on WSL, Python 3.10.19, PyTorch 2.9.1+cu128, Triton 3.5.1, NumPy 2.2.6 and tokenizers 0.22.1. Use an NVIDIA driver supporting the CUDA 12.8 runtime, a C compiler for Triton, and NVRTC. Local kernels target compute capability 8.9 by default. Install into an isolated environment. PyArrow and the Hugging Face CLI are only needed for input preparation.

~~~sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install triton==3.5.1 numpy==2.2.6 tokenizers==0.22.1 pyarrow huggingface_hub
hf download Qwen/Qwen3.5-0.8B --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 --include "*.safetensors" "tokenizer.json" --local-dir weights
python prepare_data.py
python prepare_vllm.py
python fork_check.py
python pairs.py
~~~

The expected single BF16 shard is 1,746,942,600 bytes with SHA-256 c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c. QWEN_DIR, TOKENIZER_DIR and INPUT_DATA may override weights/, the tokenizer directory and natural.json. Dataset files and upstream kernel blobs are checked against pinned identifiers before use. The adapter downloads source and rewrites imports only. Inspect it before running third-party code. The two local suites can run without the upstream kernels.

Use a fresh output folder to preserve the published raw data. Run one GPU process at a time.

~~~sh
python benchmark.py kernels --widths 32,16,8 --output rerun
python benchmark.py factorial --widths 32,16,8 --output rerun
python benchmark.py decode --widths 32,16,8 --output rerun
python summarize.py --root rerun
python pg19.py --output rerun/pg19
python pg19.py --memory --output rerun/pg19
python summarize_pg19.py --root rerun/pg19
python check_identity.py --root rerun
~~~

The PG-19 commands retrieve six text files from the official public test bucket, verify their digests, and save them outside tracked results. The two PG-19 runs should be separate processes. Build the English paper in paper/ with Tectonic or XeLaTeX and the supplied vector PDFs. Editable SVG originals accompany both diagrams.

## Map of the implementation

- pairs.cu and pairs.py implement the two scheduling choices, compact descriptors and paired update. See pair_plan and duo.
- ring.py and fold.py build the direct and fixed half-fold controls. Their NVRTC templates use beam.cu, survive.cu, ring.cu, fold.cu and front.cu.
- hybrid.py implements the full text network and beam selection. framework.py and branch.cu bind the upstream packed GDN and ReplaySSM kernels to branching histories.
- benchmark.py captures the three experiments. counts.py reconstructs work from parent IDs. The paper tables are rounded from the unrounded summaries.

## Scope and licensing

Huanfei Zong (宗焕斐), 2026. The original source code and Lean lemmas are released under the [MIT License](LICENSE). The research note, protocol, README and measurements are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The manuscript is a separate draft with rights reserved. Upstream code, text and model weights remain subject to their original licenses. They are downloaded separately. See [third-party sources](SOURCES.md).
