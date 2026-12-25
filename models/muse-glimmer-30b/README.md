# Muse Glimmer 1.5 30B (`models/muse-glimmer-30b/`)

Single DGX Spark (GB10) engine for **Muse-Glimmer-1.5-30B** (dense, 52 layers, text only) from the published NVFP4 checkpoint, with its
DFlash-2 drafter for speculative decoding. The published weights are used as they are; nothing is requantised. Drafted output is
token-identical to plain decoding, also when sampling with a fixed seed.

## Run

```bash
cargo build --release
models/muse-glimmer-30b/scripts/serve_glimmer.sh            # OpenAI-compatible API on 0.0.0.0:30000, takes ~/relay/gpu.lock
```

Weights: `~/relay/weights/Muse-Glimmer-1.5-30B-NVFP4` and `...-NVFP4-assistant` (drafter). Settings are listed in the script.
The first start prepares the drafter once, about 2.5 minutes (see "First look").
Not supported: images and video (HTTP 400), namespace tools.

## Measured (2026-12-25, one Spark)

**Agent work**: four hard coding tasks through a coding agent with tools (long prompts, reasoning on, temperature 1). Speed = tokens written / time
spent decoding, from the server's log. All four were solved both times. "Now" was measured before the model's own earlier predictions joined the drafts
(see below; another +9 % on recorded prompts of this kind), and leaves out one reply that repeated itself up to its limit, at 422 tok/s.

| Task | 2026-12-22 | Now |
|---|---:|---:|
| Sparse matrix kernel | 49.9 | 65.0 |
| Stream compaction kernel | 48.1 | 75.2 |
| 4-bit matrix kernel | 51.4 | 82.6 |
| Wallet page in HTML | 48.2 | 73.6 |
| **All** | **49.7 tok/s** | **73.3 tok/s** |

**Other text**, one stream, 400 tokens, both engines on the same day with the same prompts (tok/s):

| | Greedy, 2026-12-22 | Greedy, now | Temperature 1, 2026-12-22 | Temperature 1, now |
|---|---:|---:|---:|---:|
| Edit a file | 95 | 184 | 107 | 206 |
| Code | 76 | 107 | 58 | 100 |
| Math | 69 | 105 | 66 | 101 |
| Prose (3 texts) | 36-38 | 57-62 | 34-59 | 47-59 |

At temperature 1 the two versions draw their random numbers in different ways: the same seed gives another text, and a single text may be slower.

| | |
|---|---|
| Without the drafter | 16 tok/s |
| Four requests at once | GSM8K 307 tok/s in all (2026-12-22: 202), eight mixed requests 193 |
| One round, 48 rows | draft 8 ms + verify 63-66 ms (2026-12-22, 24 rows: 11 ms + 75-79 ms) |

| Prompt, served | Before | Now |
|---|---:|---:|
| 916 tokens | 1,184 tok/s | 1,452 tok/s |
| 3,469 tokens | 1,254 | 1,522 |
| 6,549 tokens | 1,248 | 1,505 |
| 27,768 tokens | 1,167 | 1,379 |
| 90,163 tokens | 959 | 1,114 |

| Gate | Result |
|---|---|
| Drafted = plain decoding, same seed, temperatures 0, 0.6 and 1 | 4,500 of 4,500 tokens on 6 prompts |
| Rows of random draft trees over 1-4 requests against plain decoding (`glimmer-exact`) | 89 of 89 bit-identical |
| Four requests at once against each alone, temperatures 0, 0.6 and 1 | 24 of 24 texts identical |
| GSM8K-300, greedy, low effort | 296/300 = 98.7 % (version before: 297; earlier builds: 296 and 297) |
| Loss on 12,252 tokens of repository text | 0.7120, top-1 83.77 % (2026-12-22: 0.7126, 83.79 %) |
| Against the NumPy reference (`ref/glimmer_ref.py`) | 128 tokens one by one: top-1 124/128, mean KL 1.1e-3 (2026-12-22: 124/128, 0.9e-3) |
| Needles at 2k-103k tokens, tool loop (`eval/gates.py`) | all found; 6/6 runs fixed the bugs, no repeated calls |

## What sets the speed

One pass reads all 14.5 GB of weights once, however many rows it computes. The Spark reads 246 GB/s at best, so a pass cannot take less than about
60 ms, and speed = tokens per round / time per round. Both sides were worked on: passes run close to that limit and hold twice the rows,
and the rows are better chosen (agent work: 4.5 tokens per round before, 5.6 now).

### Passes near the memory limit

- **Weights in reading order** (`glimmer_t32.cu`). At load time each matrix's codes and scales are regrouped into tiles in the order in which the
  kernels read them. The numbers are the checkpoint's own. Matrices with the same input run in one launch, and each launch is cut into 48 equal runs,
  one per SM, so that all finish together. Sums that a cut divides are put together in a fixed order.
- **Reading ahead** (`glimmer_ahead.cu`). A small helper kernel runs beside the pass and brings the next 12 MB of weights and stored keys and values
  into L2, following a count of what the pass has consumed. It hides the gaps between launches from the memory: 69.9 -> 65.2 ms for 48 rows at 20,000
  tokens of context. It only reads; if it is late or missing the results are the same. Not beside passes of more than 56 rows: their kernels take all
  registers of an SM, and the two would wait for each other.
- **L2 kept for what is needed again**: intermediate results are discarded once used instead of written back to memory, and keys and values are loaded
  so that they are evicted first.
- **Attention of a draft tree in one launch per layer** (`glimmer_att.cu`). Scores are bounded because queries and keys are normalised, so the softmax
  needs no running maximum. A row's result does not depend on the rows it shares a pass with, for passes of up to 64 rows (all draft rounds). Longer
  prompt passes cut their sums differently: when part of a prompt comes from the cache, the same request may be rounded differently.

### Better drafts

The drafter proposes tokens for the next 15 positions; a tree of the likeliest continuations, up to 47 nodes, is checked in one pass. The target
model draws every token itself, with random numbers that depend only on the seed and the token's number, and follows the tree as long as it finds its
own choice there. Nothing below can change what it writes.

- **Known random numbers** (`glimmer_engine.rs`: `Noise`). A token is the largest of log probability + noise, and the noise of the coming positions is
  known in advance. The tree is chosen for the tokens that this request will draw, not for likely tokens in general.
- **The model's own earlier predictions** (`glimmer_tree.rs`: `Said`). Most rows of a pass belong to branches that were not taken, but what the model
  expected there is a good guide to what comes on the branch it did take. The top 16 predictions of the last 8 passes are kept and matched by the
  tokens before them. No GPU time; 4.69 -> 5.10 tokens per round, +9 % speed on recorded agent prompts. `GLIMMER_HINTS=0` turns it off.
- **Two small networks** (`glimmer_tree_weights.rs`) turn what is known about a candidate - the drafter's score, the noise, what followed the same words
  earlier in the text, the earlier predictions - into the chance that the model picks it. Fitted on recorded agent work that is not in the table above.
- **First look** (`glimmer_look.rs`, `glimmer_look.cu`). Scoring all 125,888 tokens for each position was a large part of a draft. 1,024 numbers per
  token pick the best few hundred, and those are scored exactly from the drafter's own matrix. 0.04 % of the drafter's probability is missed.
  `relay glimmer-look <model> <drafter> [text files ..]` makes the file once, from what the model answers to a set of sample prompts.
- The drafter's output matrix is limited to printable ASCII tokens, typographic punctuation and special tokens (`GLIMMER_SUBHEAD=0`: all). The model itself
  always chooses from all.

Limits: prose is hard to predict, so it stays below agent work. More rows do not help: 56 rows give 2 % more tokens per round and take 4 % longer.

## Prompts

Passes of 65 rows and more use `gl_t32_bulk` (128 weight rows x 128 tokens per block, weights decoded exactly to BF16) and `gl_attn_t16` (16 rows per
attention block). What held the multiply back was copying the activations into shared memory in 16-byte pieces, which shares its way in with the warps' own
loads. Now a ninth warp has the copy engine fetch a stage in eight large copies. For that the activations lie in blocks (`blocked()` in `glimmer.cu`), written
that way by the kernels before. Gate, up and silu(gate) * up are one launch, and so are q, k, v and g. 77 -> 90 TFLOPS; passes of 1,024 rows give the same
bits as before on 26,000 tokens; passes of 100 and 200 rows differ by rounding (loss -0.0004 on average, within noise).
Tried without gain: blocks of 256 weight rows (register spills), one bulk copy per token row (28-60 TFLOPS). The drafter's own prompt part still uses `gl_t32_prompt`.

All matrices take 16-bit inputs. Meta trained the MLP for 4-bit inputs, which the chip multiplies three times faster, but they cost quality. Rounding tested
in prompt passes only (lab state 0c28ed1, 12k + 14k tokens, loss against 16-bit inputs, mean of both texts):

| MLP in prompts | Loss | Multiply, 1,024 rows |
|---|---:|---:|
| 16-bit inputs (in use) | - | 90 TFLOPS (77 before) |
| FP8 inputs and weights | +0.0002 +- 0.0006 | 100-108 TFLOPS |
| NVFP4 inputs | +0.0041 +- 0.0013 | 237 TFLOPS |

## Traps

- **Overlapped launches.** A kernel argument marked `const T* __restrict__` loads as constant data, and the assembler may move such a load above
  `PDL_WAIT`, so the kernel reads stale input: valid output, fewer accepted drafts, different runs each time. Omit `__restrict__` on inputs written by
  the previous kernel, and check the machine code (`cuobjdump -sass`: no `LDG` of such data before `ACQBULK`). The Qwen4 `df_topk16_p2` kernel has
  this problem; Glimmer no longer uses it.
- **Two kernels at once share the registers of an SM.** A helper next to a kernel that takes all of them does not run beside it but in turns with it:
  passes of 57 to 64 rows took 275 ms instead of 73.

## Tools

`relay glimmer-bench <model> <drafter|-> <dir of .ids> [tokens]`, `glimmer-exact <model> <ids> [context]`, `glimmer-score <model> <ids> [window]`,
`glimmer-pass <model> <rows,..> [ctx] [kernels]`, `glimmer-draftpass <model> <drafter> <ctx>`, `glimmer-look <model> <drafter> [texts ..]`,
`glimmer-replay <model> <drafter> <recording> <out dir>`, `glimmer-gemm <model> <rows,..>`, `glimmer-ref <model> <refdir>`,
`glimmer-pfbench <model> <ids> <rows> <lengths>`, `glimmer-pfcheck <model> <ids> <least:rows,..> [tokens]`, `glimmer-pfexact <model> <ids>`,
`eval/gsm.py`, `eval/gates.py`, `tok_check/check.py`. `GLIMMER_REC=<file>` records finished requests, `GLIMMER_ROUNDS=<file>` every draft round.
