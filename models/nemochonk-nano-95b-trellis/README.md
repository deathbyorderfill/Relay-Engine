# NemoChonk Nano 95B-A7B, trellis weights

The same model as [`nemochonk-nano-95b`](../nemochonk-nano-95b/README.md) (NVFP4), with smaller trellis-coded weights and kernels of its own. The two are
separate models in the engine: this folder has its own forward pass and its own commands (`relay nemo-trellis-...`), and the NVFP4 build is unchanged.

**Weights: [sdworld/NemoChonk-Nano-95B-A7B-Trellis-Relay](https://huggingface.co/sdworld/NemoChonk-Nano-95B-A7B-Trellis-Relay)** (49.7 GB), quantized by us.

## Measured (one DGX Spark, Preview weights)

| tok/s, `T=1` / `T=0` | NVFP4 | Trellis |
|---|---:|---:|
| Prose, 1 request | 84.4 / 86.2 | **91.3 / 102.9** |
| Code, 1 request | 97.4 / 105.0 | **116.2 / 124.8** |
| Math, 1 request | 116.6 / 120.8 | **140.0 / 151.3** |
| Edit, 1 request | 118.2 / 122.2 | **136.1 / 153.3** |
| 4 mixed requests | 158.3 / 161.8 | **185.5 / 209.8** |
| 4 prose requests | 166.0 / 171.8 | **195.1 / 222.3** |
| Prompt of 0.8K / 6.4K / 28K tokens | 3,242 / 4,447 / 4,151 | **3,646 / 5,297 / 4,906** |
| Weights in memory | about 56 GiB | **about 43 GiB** |

| Quality, `T=0`, low effort | NVFP4 | Trellis |
|---|---:|---:|
| GSM8K, all 1,319 questions | 1,281 (97.1%) | 1,280 (97.0%) |
| MMLU-Pro, 350 questions | 294 (84.0%) | 293 (83.7%) |

Speed: NVFP4 measured on 2026-12-27, trellis on 2026-12-29 (its prompt row on 2026-12-30, median of 4 runs), same scripts; a few percent of difference
from run to run is normal. Coding tasks and tool calls
have not been compared yet.

## Compared with spark.cu

[spark.cu](https://github.com/andginja/spark.cu) is another engine that runs this model on one DGX Spark. Its column holds the numbers it publishes for v12.0
(`v12-crown`); ours were measured with its test script on our Spark on 2026-12-29, the last row on 2026-12-30 (one run, before the second round under "Reading long prompts").

| tok/s | spark.cu (published) | Relay, trellis |
|---|---:|---:|
| One request, `T=1` | 120 | **130-137** |
| One request, `T=0` | 138.7 | **144.8** |
| 8 requests at once, in total | **354.9** | 207 (4 slots, the default); 262-274 (8 slots of 65K) |
| First read of a 32K prompt | **11,171** | 4,976 |

Relay is faster with one request; spark.cu is faster with many at once and when it reads a long prompt for the first time. With 4 slots, four of the eight
requests run and the rest wait.

The one-request rows are the median over the script's mix of ten kinds of prompts (code, math, JSON, prose and others), so they differ from the table above.
spark.cu's last two numbers come from another benchmark (SparkModelBench, Protocol 5), whose prompts may differ from the ones we ran.

## What is different
- Kernels for the trellis codes (`kernels/nemo_nq.cu`, `nemo_fq.cu`, `nemo_fq2.cu`), in prompts and in decoding.
- Draft trees (`NEMO_TREE=1`, on by default): several possible next words are checked in one pass, with one or two active requests.
- A 2-bit copy of the output head makes a shortlist at temperature 0 (`NEMO_HEAD2=1`, on by default); the shortlist is then scored with the
  full-precision head.

Draft trees and repeated runs do not change the text: 34 of 34 test answers (24 short, 10 on long prompts, `T=0` and `T=1`) were identical to plain decoding
with one active request, and identical again when repeated. The shortlist is an approximation with a safety margin (`NEMO_SLACK2`, default 8.5): on 400,000
recorded states the largest gap was 7.25, so none would have been missed, but that is a measurement, not a guarantee.

## Long conversations

Until 2026-12-30 writing got slower as a conversation grew: past 2,048 tokens every new word compared itself with every earlier one, in kernels that spent most of
their time waiting. Those kernels (`nm_idx_score`, `nm_topk2`, `nm_attn`, `np_score_cut`) are rewritten. One request, `T=0`, 300 new tokens on source code:

| Tokens before | Before, tok/s | Now, tok/s |
|---|---|---|
| 3,196 | 85 | 102 |
| 20,326 | 82 | 122 |
| 68,596 | 60 | 112 |
| 127,041 | 44 | 102 |
| 222,195 | 32 | 104 |
| 4 requests at 20,000 each | 38 each | 56 each |

First reads of very long prompts are faster too (68,596 tokens: 11.3 s to 10.2 s; 127,041, of which 23,000 were known: 27.5 s to 22.8 s). Drafts no longer copy the
recurrent state for every drafted token but write down what each one changes, which saves 1.3 GB of memory. The text is the same: every compared answer was identical to
the earlier build. A prompt that does not fit the context is refused with HTTP 400 `context_length_exceeded`, and `/v1/models` tells the context length.

## Reading long prompts
Third round, 2026-12-31: reading is another 1-3 % faster and the text is the same. Only this model has the change; the other models keep their kernels.

| tok/s | Before | Now |
|---|---:|---:|
| In the engine, 1K / 4K / 8K / 32K tokens | 4,364 / 5,882 / 6,261 / 6,084 | 4,405 / 6,061 / 6,433 / 6,263 |
| Through the server, 6.4K / 27.6K tokens | 6,173 / 6,018 | 6,314 / 6,151 |
| Writing, one request: prose / code / math / edit, `T=0` | 106.1 / 129.3 / 149.4 / 157.5 | 106.4 / 129.6 / 149.3 / 157.4 |
| GSM8K, 1,319 questions | 1,280 | 1,280 |
| MMLU-Pro, 350 questions | 295 | 295 |

The tokens of a pass are sorted by expert in three parallel steps, the write before a state layer makes that layer's input rows, and key lists that do not fit are
redone without waiting for the GPU. All 1,669 answers were identical to the build before. `LAB_FORCE_MISS=1` is a test switch that takes the way for lists that do not fit.

Second round, 2026-12-31. Time to the first word through the server, one request, source code, best of 2-3 runs:

| Prompt, tokens | Before | Now | Now, tok/s |
|---|---:|---:|---:|
| 1,460 | 0.41 s | 0.33 s | 4,465 |
| 4,819 | 1.00 s | 0.85 s | 5,682 |
| 9,972 | 2.05 s | 1.74 s | 5,746 |
| 20,302 | 4.09 s | 3.47 s | 5,848 |
| 41,885 | 8.81 s | 7.37 s | 5,682 |
| 72,538 | 16.35 s | 13.06 s | 5,553 |

Experts take their tokens in groups of 256, the recurrence does a token's four products in one go, and the steps around the feed-forward matrices no longer write
out what only the next step reads. Prompts round slightly differently, so wording can differ from the earlier build. Checks, before and now: 198 of 200 GSM8K problems asked
behind 4,100-token documents and 199 of 200 numbers hidden in them, the same ones missed; loss on 66,000 tokens of text +0.004 +- 0.006 (mean of 7 runs each).
Passes of 1,024 and 8,192 tokens now give the same bits. `NEMO_NQ256=0 NEMO_REC1=0 NEMO_DIRECT=0 NEMO_NB_UNPACK=0 NEMO_PX_MIN=2048` goes back.

First round: since 2026-12-30 passes of 2,048 tokens or more go through faster expert kernels, and the other layers got faster too. In the engine, without the server
(mean of 2 runs):

| Prompt, tokens | Before, tok/s | Now, tok/s |
|---|---:|---:|
| 1,024 | 3,694 | 3,790 |
| 2,048 | 4,090 | **4,361** |
| 4,096 | 4,323 | **5,010** |
| 8,192 | 4,475 | **5,358** |
| 16,384 | 4,361 | **5,211** |
| 32,768 | 4,229 | **5,034** |

Decoding speed is the same. The new expert sums round slightly differently, so an answer to a long prompt can differ in wording from the earlier build. Checks,
before and now: 110 of 110 questions about long notes, 45 of 45 numbers hidden in long texts, 194 of 200 GSM8K questions (these are too short to use the new
expert kernels). `NEMO_PF=65471` goes back to the earlier expert kernels, `NEMO_NB_WIDE=0` to the earlier body kernels.

## Run

```bash
cargo build --release
hf download sdworld/NemoChonk-Nano-95B-A7B-Trellis-Relay --local-dir ~/relay/weights/NemoChonk-Nano-95B-A7B-Trellis
NEMO_MAXPOS=262144 models/nemochonk-nano-95b-trellis/scripts/serve.sh [addr] [--no-vision]
```

The download is complete; the original model is not needed. `NEMO_WEIGHTS` chooses another folder. The API model name is `nemochonk-nano`, as for the NVFP4 build.

## Text that was read before
While a prompt is read, the state after chosen tokens is written down on the way, without stopping: at the end of the instructions, where the last
messages begin, and 64, 256, 1,024 and 4,096 tokens before the end. A later request goes on from the last of these points it shares, so a change
costs about as much as it lies back from the end.

| Time to the first word, one request | Before | Now |
|---|---:|---:|
| 8K text, asked another question | 1,702 ms | **66 ms** |
| 32K text, asked another question | 1,786 ms | **73 ms** |
| Second new chat with the same 6K instructions | 1,353 ms | **37 ms** |

Reading a text for the first time is as fast as before. 110 questions asked from a save point and again from the start gave the same 110 answers.
Each of the `NEMO_SLOTS` conversations keeps up to `NEMO_SAVES` (16) save points of about 28 MB. The end of the instructions is never given up; the
others thin out with their distance from the end.

`NEMO_SLOTS` is 4 by default. With 8 requests at once, 8 slots give 262-274 tok/s in total and 4 slots 207 (the rest wait); one of 4 running requests gets
about 55 tok/s, one of 8 about 37.

Since 2026-12-31 the attention's keys, values and indexer keys are stored as the 8-bit codes they were already rounded to (and the buffers of an old attention path are
gone). The text is the same bit for bit. With 262K tokens per conversation, 8 mixed short requests, 300 tokens each, `T=0`:

| | Before, 4 slots | Now, 4 slots | Now, 8 slots |
|---|---:|---:|---:|
| Memory of the engine | 67.9 GiB | 60.6 GiB | 68.8 GiB |
| 8 requests at once, in total | 220 tok/s | 223 tok/s | **282-298 tok/s** |
| Longest wait for a first word | 5.6-6.3 s | 5.8-6.2 s | 0.1-0.4 s |
| One request | 116 tok/s | 119 tok/s | 118 tok/s |

A pass over one word takes about 1 % longer up to some 32K tokens (14.2 instead of 14.0 ms).

`NEMO_SHORT_FIRST=1` (off by default) reads the prompt with the least left first, so a short question does not wait for a long document. In one test a short question
sent right after a 127K-token document got its first word in 1.3 s instead of 25.7 s; the document's own first word came about 8 s later. A prompt that was passed over
eight times goes next.

The tokenizer, chat format, HTTP server, picture encoder and draft vocabulary are shared with [`nemochonk-nano-95b`](../nemochonk-nano-95b/).
Checks: `relay nemo-trellis-selftest <weights> <ids>`, `relay nemo-trellis-cutcheck <weights> <ids>` (save points), `relay nemo-trellis-score <weights> <ids> [out]`.

The trellis code books come from [FITQ](https://github.com/Morrowmake/fitq); see [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).
