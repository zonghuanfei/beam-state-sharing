# Earlier experiment design (v0.2.0)

This protocol describes the historical measurements and table numbering. See the [current paper map](PROTOCOL.md) for the revised study.

This repository implements a fixed-width beam-search experiment on the text stack of Qwen3.5-0.8B. The branch state under test is the recurrent FP32 matrix in each of 18 Gated DeltaNet layers. Convolution history and six full-attention layers follow the same eager gather rule for every method. All paths include the BF16 projections, attention, feed-forward network, vocabulary scores and top-beam selection.

## Questions and controls

1. What does a full 24-step beam decode cost? The decode suite runs ring, f44, p40 and p43 in autonomous mode, plus a duplicate f44. Timing starts before the first graph and ends after the last graph, with no intermediate synchronization. Initial expansion is excluded. As in the other suites, p-method logical counts in JSON and checks.csv refer to steps 9–24 only.
2. How much time is spent in a complete decode step when the recurrent backend changes? The kernels suite evaluates a direct CUDA implementation, two vLLM Triton kernels, a local half-fold implementation, and the joint algorithm. Each route uses its own recurrent state. The direct implementation records beam parents, input tokens and incoming path scores. Every timed step copies these three small reference vectors for **each** method and still executes model scoring and beam selection. This fixes the branching work when FP32 reduction order changes the selected paths. It measures a full-model fixed-path replay. It does not measure a vLLM server, request queues or service throughput.
3. Which operations matter under independent beam selection? The factorial suite crosses three ways to read the matrix with two checkpoint choices. Each method selects its own next beam. Within this suite all variants use the same CUDA kernel, physical buffers, ring rotation, inputs and update precision. Each uses an identical state payload at a given width. The planning code depends on the switch values.

| ID | Meaning |
|---|---|
| ring | Direct FP32 matrix update. Layers share one rotating scratch layer. |
| vFull | vLLM packed GDN single-token update integrated into this decoder. |
| vReplay | vLLM ReplaySSM GDN single-token update with FP32 buffers of length 8. |
| f44 | Local fixed half-fold, with 8 nominal transitions and a stride of 4. |
| p40 | Independent reads and fixed half-fold. |
| p45 | Independent reads and deepest shared checkpoint. |
| p41 | Adjacent pairs within an old checkpoint and fixed half-fold. |
| p44 | Adjacent pairs within an old checkpoint and deepest shared checkpoint. |
| p42 | Deepest-common-prefix pairs and fixed half-fold. |
| p43 | Deepest-common-prefix pairs and deepest shared checkpoint. |
| repeat | A second timing of f44 for kernels and decode or p41 for factorial. |

The StateCake paper describes shared half-folding, backward query propagation, versioned storage, reference counts and plan selection. f44 isolates its half-fold choice in a local forward-replay implementation. The original StateCake system is not measured. The nearest simple alternative for the **pairing decision** with the same checkpoint rule is p44. Comparing p43 only to p40 would conflate pairing, the choice of partners, and checkpoint placement.

## Adapter boundary

The pinned vLLM functions consume packed QKV, gates and a private indexed state slot for each active decode row. They perform normalization and gating inside the kernel. Our CUDA path receives normalized Q and K, V, decay and mixing coefficients prepared in the timed graph. The external kernel bodies and launch configuration functions are taken from the exact upstream blobs in prepare_vllm.py. The import adapter supplies Triton, the standard exponential and logarithm operations and CUDA capability checks. No vLLM scheduler or public serving API runs in this experiment.

Both external kernels use the same GPU adapter. One child retains the parent's slot and additional children copy the matrix to vacated slots. ReplaySSM copies the allocated ring of a duplicate when the committed history is nonempty. At most one writer uses any slot after that copy stage. The first indexed slot is 1, as required by the upstream implementation. Direct CUDA reads the parent and writes to a rotating output slot. These different costs are included, so their timings characterize the complete integrations. A large difference against vFull or vReplay cannot be assigned to the mathematical rules alone.

## Recording and measurement

We take the first 32 tokens of six prompts, alternating English WikiText and Chinese CMRC2018. The prompt pool uses source order, whitespace stripping and stable removal of duplicate text. The exact selection and upstream revision checks appear in prepare_data.py and hybrid.py. These prompts have been used in prior development. This is a paired engineering comparison on reused inputs, without a claim of out-of-domain generalization.

Each prompt has 24 explicit decode steps after prefill and initial expansion. Fixed length is used even if the model emits EOS. In the kernels and factorial suites, steps 1–4 are the short window. Steps 5–8 fill the log. Steps 9–24 are the main window. Host wall-clock time brackets synchronized CUDA graph replay, excluding graph capture, prefill, model loading and additional correctness checks. We take the median of four interleaved repetitions for each prompt and then average six prompt medians. Adjacent orders reverse. Throughput gain is 100 times the ratio of the two average times minus 100. A step advances the entire beam, so comparing different beam widths via the step count alone is inappropriate.

The logs contain parent indices, numerical checks, input and output digests, and state payload in bytes. They contain no model weights. Candidate overlap compares sets of (parent, token) pairs at the same input step. Each entry corresponds to one selected candidate. Final logit error compares all scores after the last step. These metrics do not measure answer quality. Within the CUDA paths, the checks require equal candidate identities and exact final logits. The custom kernel tests also compare reconstructed matrices at every step. Candidate agreement for external kernels is reported separately.

The working-set counter covers the allocated matrix pool, history and index buffers for one method. Temporary activations, graph storage, code and model weights are outside this counter. Multiple graphs are captured in one process for rotation. It is not a peak GPU-memory measurement.

## References

- [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- [DeltaLog](https://arxiv.org/abs/2608.15533)
- [ReplaySSM](https://arxiv.org/abs/2610.13778)
- [OneLA](https://arxiv.org/abs/2609.12399)
- [StateCake, section 3.3](https://arxiv.org/pdf/2612.14411#page=6)
- [Bundling, a prior formulation of grouped longest common prefixes](https://zibada.guru/gcj/ks2020a/problems/)
- [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [vLLM source tree](https://github.com/vllm-project/vllm/tree/main/vllm/third_party/flash_linear_attention/ops)

## Independent 512-token transfer test

The width sweep uses six development prompts. The PG-19 run replaces them with six previously unused book openings at width 16, keeps the measurement procedure of the decode suite, and changes the attention cache allocation to 536 positions. Every method is timed with its own choices. The 512-token PG-19 inputs, Qwen3.5-0.8B and 16 branches follow the dense Qwen evaluation in [StateCake, sections 6.1 and 6.4](https://arxiv.org/pdf/2612.14411). The sources do not identify these six particular excerpts. GPU, runtime, reference implementation and timing interval are specific to this experiment. No speed relative to their reported results can be inferred.

PG-19 IDs 0 through 5 correspond to file IDs 10146, 10321, 10356, 10762, 12204 and 15562 in that order. Each prompt uses the first 512 tokenizer IDs from the opening 10,000 Unicode characters. All books are downloaded from the official public test bucket. Baselines, interleaving, four repetitions, digest checks and the 24-step decode boundary match the primary sweep. The parent maps in results/pg19/decode_16.jsonl enable a second test of the replay identity. Each per-step count is a logical count for one recurrent layer.

A fresh process measures peak PyTorch bytes allocated on the first book for one method at a time. The model-only allocation is recorded before the prompt, prefill context and graph buffers are created. Each method prepares its own graphs, runs a warm-up, resets the peak counter, and repeats initialization plus a 24-step decode. All four have the same resident allocation before decoder construction. The report subtracts model-only bytes from the measured peak. It does not measure the device-wide peak or total CUDA reservation. This probe differs from the logical state payload in checks.csv.

## Reading the four paper tables

1. Continuous decode times come from times.csv for the decode suite (ms per step times 24) and pg19/summary.csv. Normalize each row by its own direct time. Each output-depth step extends a complete beam.
2. Compare p43 with f44 and p40 on the same rows. In pg19/summary.csv, joint_gain_percent and joint_wins compare p43 to the method on the current row. The repeat row reuses f44.
3. Use the factorial steady_ms rows in times.csv and per-layer counts in checks.csv. The ordering is p40, p45, p41, p44, p42 and p43. The identity script checks both cut rules for each of 576 trajectory steps plus 8,400 small random steps.
4. Use the kernels steady_ms rows for the external comparison. The table reports elapsed time per full-model step on a common path. The actual external kernels, adapter, normalization and branching policies all contribute. This does not benchmark the full vLLM service.
