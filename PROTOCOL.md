# Reproducing the beam-state experiments

## Evidence map

Run **python verify.py** from the snapshot root for a CPU-only check. It reads the traces, validates run order and completeness, enumerates small instances and regenerates all derived CSVs in a temporary directory. Use Python without optimization so that assertions are active. Python 3.12.4 was used to check the release. The GPU environment is listed below.

| Paper item | Published values under results/paper | Underlying records under results |
| --- | --- | --- |
| Table 1 | [rolling.csv](results/paper/rolling.csv) | final_32.csv and final_32.jsonl |
| Figure 2 | [paired_prompts.csv](results/paper/paired_prompts.csv) | final_32.csv |
| Table 2 | [operations.csv](results/paper/operations.csv) | final_32.jsonl and factorial_32.jsonl for the steady-window check |
| Table 3 | [layers.csv](results/paper/layers.csv) | micro_64, micro_128 and micro_256 |
| Figure 3 | [hierarchy.csv](results/paper/hierarchy.csv) | short_128.jsonl and micro_128.csv |
| Table 4 | [transfer.csv](results/paper/transfer.csv) | fresh_128.csv and fresh_128.jsonl |
| Table 5 | [screen.csv](results/paper/screen.csv) | short_64, short_128 and short_256 |
| Table 6 | [legacy.csv](results/paper/legacy.csv) | earlier decode_8, decode_16, decode_32 and pg19 |
| Convolution control | [roll_only.csv](results/paper/roll_only.csv) | roll_32.csv and roll_32.jsonl |

Figure 1 illustrates two branching examples. The last two columns of operations.csv refer to the earlier steady window of steps 9–24. The last column of hierarchy.csv is an additional full-model screen at two rows per warp. Figure 3 uses four rows per warp for the isolated state time. Experimental suffixes 32, 64, 128 and 256 denote beam widths.

## Timing and inputs

All complete-decoder runs use the text network of Qwen3.5-0.8B, with BF16 projections, FP32 recurrent state, 18 recurrent layers and six full-attention layers. One request is active at a time. An untimed prefill and initial expansion precede the measured steps. Each step advances the full beam. All paths score the vocabulary and choose their own beams with cumulative log probabilities. Early stopping and length penalties are disabled.

The input index alternates WikiText-2 test and CMRC2018 validation. The preparation script pins revisions and checks digests. After deterministic filtering, the decoder takes the first 32 tokens of each selected passage. Rolling comparisons reuse indices 18–23. The screen and isolated measurements use 24–29. The independent six-step decoder comparison uses 30–35. The earlier 512-token PG-19 study is reported separately.

A synchronized host clock covers consecutive CUDA Graph replays, including state planning, other model layers and beam selection. Model loading, graph construction, prefill, initial expansion and separate correctness passes are excluded. Isolated state trials use CUDA events over six steps and 18 recurrent layers, with recorded parent paths and synthetic control vectors. This isolates the state path from the rest of the network.

The new studies contain 1,488 full-model timing rows and 1,764 isolated timing rows. Each prompt has four repetitions for the decoder and six for the isolated trials. A randomized ordering is followed by its reverse. Divide the window duration in milliseconds by the number of timed steps. Take the median per method and prompt, then the arithmetic mean over the six prompts. Report 1,000 divided by this mean for steps per second. For candidate A and comparator B, the gain is 100 × (mean time of B / mean time of A − 1). A win means a smaller per-prompt median. Compute comparisons inside one timing suite.

## Reading the controls

- **ring** directly updates a matrix from its parent. **f44** runs the dedicated forward half-fold path. **p40** turns off both policies in the joint kernel. **p43** uses both. The same-kernel comparison holds convolution and attention handling constant.
- **old** gathers convolution history eagerly. **copy** fuses the convolution and a three-row shift. **detach** uses a separate index. **linked** and **indexed** share an existing ancestry index. **sibling** and **reuse** also share reads inside execution groups. The four-slot history adds 13.5 MiB at width 32 relative to three slots.
- The optional **kv** suffix recovers the generated suffix using spare positions in a fixed dense allocation. Let P be the prompt length, T the timed steps and C the capacity. The path requires finite values, a causal mask and C ≥ P + 2T − 1. Here P = 32, T = 24, C = 96. A separate T × B array stores int32 indices. The method assumes a single request and a known horizon.
- **rank0** replays independently from a shared prefill matrix. **rank1/2/3** group adjacent ranks in twos, fours or eights. **tree1/2/3** use ancestry at the same sizes. The numeric row option and r-suffix denote value rows per warp. Short logs have at most eight steps and no refresh. The 512-reader test is a single-layer correctness check.

The correctness pass compares the ordered parent-token digest over all steps and the final logits digest within each local suite. The stored trace is the shared result after the check. Old logs store incoming parents and new logs store the selected outgoing parents. The verifier compares their 23 overlapping steps and final logits for each rolling prompt. A change of hardware or software may alter floating-point results. Keep independent reruns separate from the released records and investigate diverging digests before comparing work counts.

## GPU reproduction

Run the commands below in a **separate copy** of the full snapshot. The scripts use fixed names and overwrite their output CSV and JSONL files there. Run one GPU process at a time. Retain the earlier declaration and trace files for the archive check.

The measured platform used Ubuntu on WSL, Python 3.10.19, PyTorch 2.9.1+cu128, Triton 3.5.1, NumPy 2.2.6 and tokenizers 0.22.1. Use an NVIDIA driver supporting the CUDA 12.8 runtime, a C compiler for Triton, and NVRTC. Local kernels target compute capability 8.9 by default. Install into an isolated environment. PyArrow and the Hugging Face CLI are only needed for input preparation.

~~~sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install triton==3.5.1 numpy==2.2.6 tokenizers==0.22.1 pyarrow huggingface_hub
hf download Qwen/Qwen3.5-0.8B --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 --include "*.safetensors" "tokenizer.json" --local-dir weights
python prepare_data.py
~~~

The expected single BF16 shard is 1,746,942,600 bytes with SHA-256 c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c. QWEN_DIR, TOKENIZER_DIR and INPUT_DATA may override weights/, the tokenizer directory and natural.json. Dataset files and upstream kernel blobs are checked against pinned identifiers before use. For the optional external integrations, prepare_vllm.py downloads the pinned upstream source and adapts its imports. Review external code before executing it.

### Rolling and short-log studies

~~~sh
python wide.py 32 64 128 256 512
python taps.py
python nested_check.py
python experiment.py 128
python experiment.py 64
python experiment.py 256 --methods rank0,tree1,rank2,tree2
python micro.py 128 64 256
python compare.py roll 32 24 p43.old,p43.copy,p43.linked,p43.sibling,f44.detach,p40.linked,ring.detach --cool 5
python compare.py fresh 128 6 rank0.old.2,tree1.old.4,tree1.copy.4,rank1.reuse.4,tree1.indexed.4,tree1.reuse.4 --cool 5 --first 30
python compare.py final 32 24 p43.old,p43.linked,p43.linked.2.kv,p43.linked.4.kv,p40.linked.2.kv,f44.detach.2.kv,ring.detach.2.kv --cool 5
python audit_wide.py
python paper_tables.py
~~~

The isolated suite reads the short-study traces, so keep this order. The rolling commands use a five-second pause between prompts. The new paper tables also read historical experiments for the appendix. The released numbers are independently checkable with verify.py before any new runs. After remeasurement, use audit_wide.py and paper_tables.py to inspect the new trials. A different GPU can produce different timings.

### Earlier studies

The [earlier protocol](PROTOCOL-v02.md) gives the original controls and timing window. Use the original v0.2.0 snapshot when exact historical source is required. The following commands use an independent output folder.

~~~sh
python prepare_vllm.py
python fork_check.py
python pairs.py
python benchmark.py kernels --widths 32,16,8 --output rerun
python benchmark.py factorial --widths 32,16,8 --output rerun
python benchmark.py decode --widths 32,16,8 --output rerun
python summarize.py --root rerun
python pg19.py --output rerun/pg19
python pg19.py --memory --output rerun/pg19
python summarize_pg19.py --root rerun/pg19
python check_identity.py --root rerun
~~~

The two PG-19 invocations run in separate processes. The optional memory check concerns an earlier full decoder on a single book. It is separate from the analytical component sizes in the paper. The fixed-path integration includes the cost of adapting third-party kernels to branching histories. No complete vLLM or StateCake deployment is measured.
