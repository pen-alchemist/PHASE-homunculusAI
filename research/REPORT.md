# PHASE streaming experiment report

**Decision.** Keep the causal four-phase stream backend. Its clearest advantage was following two linked associations under a small training budget. It also bounded inference state and reduced long-prompt processing time on this CPU. The Transformer trained faster, and the GRU predicted held-out bytes better at equal steps. There is no evidence here of frontier language competence, general reasoning superiority or hardware-independent speedups.

[Mathematics and complexity](STREAM.md) · [Reproduction and scaling commands](REPRODUCE.md) · [Raw JSONL runs](results/)

## What changed

The starting point was revision `e49d9c203d407439037be090f49583785987753ab2fd4c7a06b8bf4e1f4c4155`. Its deterministic SOLID and GAS had the same initial Laplacian. PLASMA selected neighbors after computing all token-pair scores. The block then ran conventional attention, and generation recomputed the prefix. The original model remains available as `hybrid`. Its top-k value gather now indexes batch rows directly to avoid a large expanded backward tensor.

Three hypotheses drove the new path.

1. Reading successor associations twice should support two-hop lookup. A single read should cost less and suffice for direct recall.
2. Distinct local transport, delayed dispersion and a normalized global field should carry different information. Retraining without each phase should expose its contribution.
3. Factoring prefix memory into fixed tiles should reduce training storage relative to retaining a bank at every position. Keeping only the final bank, field and short history should make incremental state independent of context length.

The stream backend has no conventional self-attention, external model or pretrained parameters. Its memory has a mathematical relationship to kernel linear attention. The [specification](STREAM.md) describes that relationship, the remaining fixed-size pairwise work and the limitations of additive storage.

## Protocol

- Each task trains a fresh model. The primary models have two layers, width 32, tied embeddings and 24 input positions. The stream model has 32 slots, two soft-gated SOLID reads, one integration step, soft learned routing, a 128-wide GELU FFN and no gas noise. The Transformer uses four rotary heads, causal PyTorch SDPA, RMSNorm and SwiGLU. The recurrent reference uses a GRU, residuals, RMSNorm and SwiGLU. Reference FFN widths are adjusted to match parameters. See [model definitions](../benchmarks/models.py).
- AdamW, constant learning rate 0.005, gradient clipping at 1, batch size 12, 300 updates, 86,400 input tokens per main run. All models see the same training samples for each seed. The two targeted probes use 150 updates. Evaluation averages 32 batches from a separate fixed generator. All training and evaluation was local on CPU.
- Development used seeds 7, 17 and, for selected pilots, 27. The one-read pilot succeeded on recall and stalled near 25% on composition. Two reads with 32 slots looked more promising. We then fixed the main configuration and used training seeds 37, 47 and 57. Entries below are means across those seeds. Where shown, ± is the sample standard deviation across training seeds. Three seeds give limited evidence, particularly when runs diverge.
- The [data generator](../benchmarks/data.py) samples four distinct keys and values from separate eight-symbol alphabets. Two-hop examples introduce four intermediate symbols and independently shuffle the second relation. Four keys in random order form the query suffix. Each label is read at its query position. Answers never enter the query suffix. A guess among the four listed values gives 25% expected accuracy. Each evaluation scores 1,536 answers. The vocabulary and relation format are shared between splits. Randomly generated tasks can repeat examples.
- The text experiment uses the repository's MIT-licensed [development plan](../DEVELOPMENT_PLAN.md), read as 26,635 bytes. Contiguous 80/10/10 splits are made before drawing windows. The test tail has only 2,664 bytes. Evaluation counts 9,216 next-byte predictions with overlapping windows. Sixteen of the 2,640 distinct complete test windows of 25 bytes occur in training. This measures within-document generalization and strongly reflects the author's vocabulary and Markdown formatting. Each text log records the input SHA-256. No outside dataset or personal information was collected.

## Equal training steps

Accuracy is in percent. Text loss is mean negative log likelihood in nats per byte, lower is better. Parameter counts are for the 25-symbol tasks. The 256-byte vocabulary adds 7,392 parameters to each model.

| Model | Parameters | One hop | Two hops | Text loss |
|---|---:|---:|---:|---:|
| Original hybrid | 28,450 | 24.61 ± 1.64 | 24.44 ± 0.79 | 2.753 ± 0.017 |
| Hybrid with 0.1 embedding standard deviation | 28,450 | 25.50 ± 1.66 | 24.93 ± 0.49 | 2.442 ± 0.050 |
| Rotary Transformer | 28,544 | 54.90 ± 39.05 | 25.09 ± 0.98 | 2.244 ± 0.026 |
| GRU | 28,416 | 24.50 ± 0.86 | 26.19 ± 0.81 | **2.127 ± 0.002** |
| PHASE stream | 28,456 | 94.73 ± 0.69 | **89.56 ± 4.56** | 2.251 ± 0.014 |
| PHASE single read | 28,392 | **100.00 ± 0.00** | 25.33 ± 0.33 | 2.230 ± 0.015 |
| PHASE gated LIQUID | 28,456 | 98.48 ± 2.63 | 88.78 ± 8.67 | 2.206 ± 0.017 |

[Recall runs](results/recall.jsonl) · [Chain runs](results/chain.jsonl) · [Text runs](results/text.jsonl)

The direct recall Transformer ranged from 27.86% to 99.67%, so training duration matters. In a separate smoke test, the original 148,048-parameter character example went from 42.6136 to 2.1682 training loss. The 106,568-parameter streaming example went from 3.8304 to 0.1506. These two examples differ in initialization and size, train on the same tiny repeated corpus and provide no held-out comparison.

### Matching elapsed training time

The [paired runs](results/time.jsonl) gave the Transformer approximately the wall time taken by 300 stream updates per seed. The table shows median training input tokens per second for each model and the Transformer's range of completed updates. Host load varied and time matching does not equalize FLOPs.

| Task and metric | PHASE | Transformer | Transformer steps | PHASE tokens/s | Transformer tokens/s |
|---|---:|---:|---:|---:|---:|
| One-hop accuracy | 94.73% | **99.09%** | 527–610 | 11,492 | 21,714 |
| Two-hop accuracy | **89.56%** | 24.80% | 571–622 | 9,799 | 20,287 |
| Text loss | 2.251 | **2.091** | 524–571 | 10,676 | 20,203 |

A [three-layer Transformer](results/depth.jsonl) with 28,576 parameters received 600 updates and scored 24.98 ± 0.91% on two hops. The log's `layers` field denotes the target PHASE depth. The `transformer-deep` control adds one layer. The result is specific to these budgets, initializations and tasks. No exhaustive baseline tuning was performed.

## What each phase contributed

Each row retrains from the same seeds. Removing a phase renormalizes the controller over the others while retaining the same parameter allocation and shared projections. These are causal interventions on the mixture, not benchmarks of pruned-kernel speed. Effects need not add.

| Intervention | One hop % | Two hops % | Text loss | Lag-8 copy % | Majority % |
|---|---:|---:|---:|---:|---:|
| All four | 94.73 | 89.56 | 2.251 | 100.00 | 100.00 |
| Remove SOLID | 24.74 | 25.48 | 2.254 | 100.00 | 100.00 |
| Remove LIQUID | 98.33 | 97.96 | 2.399 | 100.00 | 100.00 |
| Remove GAS | 97.98 | 90.32 | 2.262 | 26.79 | 100.00 |
| Remove PLASMA | 94.77 | 92.32 | 2.243 | 100.00 | 90.71 |
| Uniform four-way weights | 94.49 | 90.04 | 2.322 | — | — |
| Hard four-way routing | 91.41 | 83.38 | 2.303 | — | — |

The [lag probe](results/lag.jsonl) predicts the symbol eight positions earlier in an independent random eight-symbol stream. The [majority probe](results/majority.jsonl) asks for the majority of 23 random bits at a final query. Both were added after the initial ablations and favor particular operators. The Transformer also achieved 100% on both. These successes do not establish that each phase is necessary on general data.

SOLID carried associative lookup. LIQUID helped text but reduced two-hop accuracy here. GAS had a clear contribution at a lag built into its stencil. PLASMA helped global aggregation. The controller assigned about 58% of its average mass to SOLID on recall and 70% to LIQUID on text. Uniform routing largely preserved retrieval. The results leave open whether the learned controller adds reliable value outside the text probe.

### Follow-up configurations to retain

All variants below preserve the four phases. These comparisons informed the recommendations, so their best scores should be treated as exploratory.

| Use | Settings in addition to `backend="stream"` | Evidence |
|---|---|---|
| One-hop recall | `memory_reads=1` | 100% at 300 steps, smaller cache |
| Two-hop accuracy | `dynamics_steps=2` | [95.36 ± 2.32%](results/reads.jsonl), twice the temporal state |
| Small byte model | `memory_reads=1, gated_transport=True` | [2.186 nats per byte](results/transport.jsonl), still behind the GRU |
| Long synthetic delays | Train the main stream model, then set `address_scale=8, suppress_repeats=True` before inference | Independent examples below |

[Conditional secondary reads](results/reads.jsonl) reached 90.26 ± 3.49% on two hops. Median training throughput was 4,032 tokens/s versus 6,055 for two integration steps and 8,508 for the main step-matched run. Gathering selected rows incurs overhead, and conditional execution uses the direct scan. We keep it optional. The extra integration experiment and single-read text follow-up used the same held-out split as earlier comparisons.

## Long-delay failure and correction

A model trained at 24 positions cannot rely on absolute positions in this backend. We inserted either repeated blanks or random value symbols between the same facts and queries. No additional key or intermediate symbols were introduced. The number of facts remained four. This tests delay and interference, not storage capacity with many facts.

On the first set, two-hop accuracy at 2,048 positions was [46.27% with blanks](results/retention.jsonl) and [21.01% with distractors](results/distractors.jsonl). Repeated writes can dominate a normalized slot. Suppressing near-identical consecutive addresses raised blank performance to [89.32%](results/repeats.jsonl), with [22.48%](results/repeats-distractors.jsonl) under distractors. Sharpening the address distribution alone raised distractor performance to [77.60%](results/sharp.jsonl).

We fixed the combined intervention and drew fresh examples with seed 81001, 576 answers per training seed and condition. The same three trained checkpoints were reused without fitting to these examples.

| Two-hop condition | 24 positions | 2,048 positions |
|---|---:|---:|
| [Original, blanks](results/verify-base-blank.jsonl) | 90.05% | 48.15% |
| [Combined, blanks](results/verify-tuned-blank.jsonl) | 90.34% | 90.10% |
| [Original, distractors](results/verify-base-values.jsonl) | 90.16% | 20.20% |
| [Combined, distractors](results/verify-tuned-values.jsonl) | 90.10% | 78.82% |

The combined distractor result at 2,048 varied from 68.75% to 91.32%. One-hop accuracy in that condition changed from 88.89% to 90.39%. Sharpening may collapse nearby keys and repeat suppression can erase meaningful repeats. We leave both off by default.

## Scaling and numerical verification

[Single-request CPU profile](results/profile.jsonl), FP32, batch one, width 32, two layers, 25-symbol head, three warm-ups and medians of 11 prefill and 55 cached single-token calls. Weights are newly initialized. The Transformer uses a preallocated KV cache. The measurements include eager execution overhead and may vary with concurrent host work.

| Prompt | Stream prefill ms | Transformer prefill ms | Stream step ms | Transformer step ms | Stream cache KiB | Transformer cache KiB |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 2.62 | 1.29 | 1.64 | 0.69 | 19 | 16.5 |
| 128 | 3.59 | 1.63 | 1.39 | 0.62 | 19 | 64.5 |
| 512 | 6.36 | 10.32 | 1.42 | 0.83 | 19 | 256.5 |
| 2,048 | 25.97 | 69.48 | 2.12 | 0.96 | 19 | 1,024.5 |
| 8,192 | 154.90 | 809.75 | 1.66 | 2.23 | 19 | 4,096.5 |

The one-read stream cache occupied 11 KiB. At 8,192 positions, the two-read stream saved 99,944,456 bytes of non-parameter tensor storage for backward versus 57,901,128 for SDPA. These are unique saved storages, not process peaks. Bounded decoding state does not imply lower training memory. The implementation uses linear work in sequence length for fixed width, slot count, tile size and depth. Its slot bank can be expensive at larger widths.

The [operator tests](../tests/unit/test_stream.py) compare tiled reads, final state and gradients against a literal double-precision recurrence. They also check the original ring's spring-energy gradient and Fourier-mode heat decay. [Integration tests](../tests/integration/test_stream.py) cover future and cross-batch perturbations, exact zero gradients outside a prefix, masked gaps, partition equivalence, fixed backing storage, checkpoint reload, BF16 autocast and generation beyond the training window. [Benchmark tests](../tests/integration/test_benchmarks.py) verify label construction, parameter matching, reference causality and cache agreement.

**Scope.** The evidence supports further work on associative memory and long-prefix processing. The immediate engineering bottlenecks are the cost of the slot bank, Python overhead for small inputs and slow training compared with optimized SDPA. Larger licensed corpora, new relation formats, more simultaneous associations, conflicting writes, GPU kernels and broader contemporary baselines remain unverified. No multimodal, tool-use or deployment capability follows from these experiments.
