# NemoChonk Nano 95B-A7B: trellis build (`fitq2.0/`)

A separate engine build that runs **NemoChonk Nano 95B-A7B** with trellis-coded weights on one NVIDIA DGX Spark (GB10). The NVFP4 build in
[`models/nemochonk-nano-95b/`](../models/nemochonk-nano-95b/) stays the main one.

**The trellis weights are not published yet**, so for now this folder is the engine code only.

## What it adds
- About 43 GiB of weights in memory, roughly 13 GiB less than the NVFP4 build.
- Faster prompt kernels.
- Draft trees (`NEMO_TREE=1`): several possible next words are checked in one pass, with one or two active requests.
- A 2-bit copy of the output head to shortlist words at temperature 0 (`NEMO_HEAD2=1`). The shortlist is then scored with the full-precision head.

## Measured (one DGX Spark, Preview weights, 2026-12-29)

| tok/s, `T=1` / `T=0` | NVFP4 build | This build |
|---|---:|---:|
| Prose, 1 request | 84.4 / 86.2 | **91.3 / 102.9** |
| Code, 1 request | 97.4 / 105.0 | **116.2 / 124.8** |
| Math, 1 request | 116.6 / 120.8 | **140.0 / 151.3** |
| Edit, 1 request | 118.2 / 122.2 | **136.1 / 153.3** |
| 4 mixed requests | 158.3 / 161.8 | **185.5 / 209.8** |
| 4 prose requests | 166.0 / 171.8 | **195.1 / 222.3** |
| Prompt of 0.8K / 6.4K / 28K tokens | 3,242 / 4,447 / 4,151 | **3,615 / 4,539 / 4,258** |
| GSM8K, 200 questions | 195 | 194 |

The NVFP4 column was measured on 2026-12-27 with the same scripts. Speeds move by a few percent from run to run.

## Same answers
Draft trees and repeated runs do not change the text: 34 of 34 test answers (24 short, 10 on long prompts, `T=0` and `T=1`) were identical to plain
decoding with one active request, and identical again when repeated.

The 2-bit shortlist is an approximation with a safety margin (`NEMO_SLACK2`, default 8.5). On 400,000 recorded states the largest gap was 7.25, so none
would have been missed, but that is a measurement, not a guarantee. `NEMO_HEAD2=0` turns it off.

## Build and run

```bash
cd fitq2.0
cargo build --release
NEMO_NQ=/path/to/nq NEMO_BODY=/path/to/body \
  ./target/release/relay-fitq2 nemo-serve ~/relay/weights/NemoChonk-Nano-95B-A7B-Preview 127.0.0.1:30001
```

`--no-vision` leaves the picture encoder out.

The trellis code books come from [FITQ](https://github.com/Morrowmake/fitq); see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
