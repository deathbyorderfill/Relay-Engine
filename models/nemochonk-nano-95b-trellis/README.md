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
| Prompt of 0.8K / 6.4K / 28K tokens | 3,242 / 4,447 / 4,151 | **3,615 / 4,539 / 4,258** |
| Weights in memory | about 56 GiB | **about 43 GiB** |

| Quality, `T=0`, low effort | NVFP4 | Trellis |
|---|---:|---:|
| GSM8K, all 1,319 questions | 1,281 (97.1%) | 1,280 (97.0%) |
| MMLU-Pro, 350 questions | 294 (84.0%) | 293 (83.7%) |

Speed: NVFP4 measured on 2026-12-27, trellis on 2026-12-29, same scripts; a few percent of difference from run to run is normal. Coding tasks and tool calls
have not been compared yet.

## Compared with spark.cu

[spark.cu](https://github.com/andginja/spark.cu) is another engine that runs this model on one DGX Spark. Its column holds the numbers it publishes for v12.0
(`v12-crown`); ours were measured on 2026-12-29 with its test script on our Spark.

| tok/s | spark.cu (published) | Relay, trellis |
|---|---:|---:|
| One request, `T=1` | 120 | **130-137** |
| One request, `T=0` | 138.7 | **144.8** |
| 8 requests at once, in total | **354.9** | 207 (4 slots, the default); 262-274 (8 slots of 65K) |
| First read of a 32K prompt | **11,171** | 4,380 |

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

The tokenizer, chat format, HTTP server, picture encoder and draft vocabulary are shared with [`nemochonk-nano-95b`](../nemochonk-nano-95b/).
Checks: `relay nemo-trellis-selftest <weights> <ids>`, `relay nemo-trellis-cutcheck <weights> <ids>` (save points), `relay nemo-trellis-score <weights> <ids> [out]`.

The trellis code books come from [FITQ](https://github.com/Morrowmake/fitq); see [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).
