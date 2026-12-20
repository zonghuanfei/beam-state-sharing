# Shared Checkpoints and Hierarchical Replay for Recurrent Beam Search

[English paper (PDF)](paper/paper.pdf) · [中文稿（PDF）](paper/beam-state-sharing.zh.pdf) · [LaTeX](paper/paper.tex) · [Proofs](THEORY.md) · [Experiment protocol](PROTOCOL.md) · [Table data](results/paper/) · [Reproduction](#reproduce-the-results)

Two beams may diverge at the next token yet have exactly the same history up to that point. A recurrent decoder can exploit this twice. At a refresh, each cohort writes a single checkpoint after its last common update. Between refreshes, readers that still share updates replay them together. Both decisions use ancestry, preserving the beam selection rule.

![Two decisions on a branching history](paper/two-decisions.svg)

The paper derives the latest feasible checkpoint for fixed cohorts, an exact count for paired replay, the overlap between these savings, and a tight execution count for balanced groups of two, four or more readers. The code includes a GPU implementation and the measured branch traces. The Chinese PDF accompanies the English paper from v0.3.0.

## Full decoder at beam width 32

Qwen3.5-0.8B, one RTX 4070 Laptop GPU, one request, 32 input tokens and 24 timed decoding steps. Each method scores the full vocabulary and chooses its own beams. The clock starts after prefill and initial expansion. Each prompt contributes its median of four repetitions. The table averages those times over six prompts. The last column measures the joint method's step-rate gain over the row.

| Execution path | ms per 24 steps ↓ | Beam steps/s ↑ | Joint gain |
| --- | ---: | ---: | ---: |
| Direct recurrent writeback | 402.98 | 59.56 | +23.93% |
| Dedicated half-fold kernel | 333.35 | 72.00 | +2.51% |
| Same kernel with both scheduling decisions off | 335.42 | 71.55 | +3.15% |
| Previous implementation of the joint method, timed alongside | 343.18 | 69.93 | +5.54% |
| **Joint method** | **325.17** | **73.81** | — |

[All seven paths](results/paper/rolling.csv) · [Per-prompt times](results/paper/paired_prompts.csv) · [Individual trials](results/final_32.csv)

The **3.15%** comparison holds the surrounding implementation fixed. The full **23.93%** also includes deferred writeback. The previous implementation already uses both scheduling decisions. Its **5.54%** gap measures changes to convolution history and attention-cache handling. These percentages have different denominators. The joint method wins on five of six inputs against each of the two log-based controls and on all six against direct writeback.

Across the same 24 steps and six traces, the joint policy uses 2,524 logical checkpoint loads and 14,315 replayed updates per recurrent layer, compared with 4,608 and 25,344 with both decisions off. Both write 264 checkpoints. The logical counts in [Table 2](results/paper/operations.csv) differ from the shorter steady window reported in the earlier study. The local rolling log paths use about 690.27 MiB for recurrent matrices, logs and metadata at this width. Direct writeback uses about 608 MiB. These are component sizes, excluding other decoder buffers.

## How large should a replay group be?

![Replay count and time by group size](paper/group-cost.svg)

At width 128, groups of eight remove the most replay. Pairs give the lowest isolated state time among these group sizes. Across widths 64, 128 and 256, ancestry pairs improve [isolated recurrent-layer throughput](results/paper/layers.csv) by 6.40–7.21% over rank pairs at the same row setting. The [separate 128-beam decoder comparison](results/paper/transfer.csv) favors rank pairs, which take 172.90 ms for six steps versus 176.04 ms for ancestry pairs. The latter improve throughput by 9.61% over the independent, eager path. The balance changes with the workload and the implementation.

The half-fold control implements a local forward-replay rule motivated by section 3.3 of StateCake. No complete StateCake runtime was benchmarked. All new measurements use one model and one device. The equality checks concern ordered beam choices and final logits. See the [scope of the comparisons](PROTOCOL.md).

## Reproduce the results

Use a clean checkout and Python 3.10 or later. The CPU checks need only the standard library. The checksum command applies to the released snapshot.

~~~sh
sha256sum -c SHA256SUMS
python verify.py
~~~

The verifier checks the traces, compares the counts with small exhaustive searches and rebuilds 15 CSV files in temporary storage, including the nine files used for the tables and plots. It leaves the checkout unchanged. The optional command `lean Frontier.lean` checks seven supporting lemmas with Lean 4.36.0 and Std. The hierarchical extension has a written proof and an enumeration test. Build the paper with Tectonic from the paper directory. The editable SVGs and vector PDFs are included.

For accelerator experiments, follow the [environment setup and commands](PROTOCOL.md#gpu-reproduction) in a separate working copy. The timing scripts write to the results directory. Weights, prompt texts and third-party runtime files are downloaded separately.

## Code and evidence

- [pairs.cu](pairs.cu) implements two-reader planning and replay. [block.cu](block.cu) handles balanced groups across warps.
- [hybrid.py](hybrid.py) implements the text decoder. [compare.py](compare.py) times the matched paths. [taps.py](taps.py) and [suffix.py](suffix.py) handle convolution history and attention suffixes.
- [counts.py](counts.py), [nested_check.py](nested_check.py) and [audit_wide.py](audit_wide.py) check operation counts and recorded trials. [paper_tables.py](paper_tables.py) generates the paper data.
- [Earlier protocol](PROTOCOL-v02.md) documents the historical width sweep, PG-19 and fixed-path comparisons in the appendix. They retain their own timing boundaries.

## Attribution and licensing

Copyright 2026 Huanfei Zong. Original source code and Lean lemmas are available under the [MIT License](LICENSE). The README, mathematical notes, protocols and measurements are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The paper, its source and figures are a separate draft with rights reserved. Third-party materials retain their own terms. See [sources](SOURCES.md).
