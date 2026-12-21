#!/usr/bin/env python3
"""Stream ONLY the 376 BF16 trunk matrices (~13.5 GiB) from Xylolabs Uncensored Flash
into a single safetensors file for GPU GPTQ LM3 calibration.
Uses coalesced <=64 MiB HTTP Range spans (~150-250 MB/s, ~60-90s total).
"""
import collections, concurrent.futures, json, os, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_pruned_uncensored_flash import (
    XYLO_REPO, XYLO_URL, http_get, http_range, fetch_st_header, is_trunk_lm3, write_st
)

OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/serverdestroyers/relay/tools/flash_quant/_tmp_xylo_trunk_bf16.safetensors"

def main():
    t0 = time.time()
    print(f"Fetching index from {XYLO_REPO}...", flush=True)
    wm = json.loads(http_get(f"{XYLO_URL}/consolidated.safetensors.index.json"))["weight_map"]
    shards = sorted(set(wm.values()))
    hdrs = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {sh: ex.submit(fetch_st_header, f"{XYLO_URL}/{sh}") for sh in shards}
        for sh, f in futs.items():
            hdrs[sh] = f.result()

    by_shard = collections.defaultdict(list)
    tot_bytes = 0
    tot_n = 0
    for k, sh in wm.items():
        base, hdr = hdrs[sh]
        info = hdr[k]
        shape = tuple(info["shape"])
        if len(shape) != 2 or not is_trunk_lm3(k, shape):
            continue
        assert info["dtype"] == "BF16", f"{k} dtype {info['dtype']}"
        o0, o1 = info["data_offsets"]
        by_shard[sh].append((base + o0, base + o1 - 1, k, shape))
        tot_bytes += (o1 - o0)
        tot_n += 1

    GAP_MAX = 4 * 1024 * 1024
    SPAN_MAX = 64 * 1024 * 1024
    spans = []
    for sh in sorted(by_shard):
        items = sorted(by_shard[sh], key=lambda x: x[0])
        cur_s = cur_e = None
        cur_items = []
        for it in items:
            a, b = it[0], it[1]
            if (b - a + 1) > SPAN_MAX:
                if cur_items:
                    spans.append((sh, cur_s, cur_e, cur_items))
                    cur_items = []
                spans.append((sh, a, b, [it]))
                cur_s = cur_e = None
                continue
            if cur_items and (a - cur_e <= GAP_MAX) and (b - cur_s + 1 <= SPAN_MAX):
                cur_e = max(cur_e, b)
                cur_items.append(it)
            else:
                if cur_items:
                    spans.append((sh, cur_s, cur_e, cur_items))
                cur_s, cur_e, cur_items = a, b, [it]
        if cur_items:
            spans.append((sh, cur_s, cur_e, cur_items))

    span_bytes = sum(e - s + 1 for _, s, e, _ in spans)
    print(f"Downloading {tot_n} BF16 trunk matrices ({tot_bytes/1024**3:.2f} GiB) in {len(spans)} spans ({span_bytes/1024**3:.2f} GiB wire)...", flush=True)

    # Stream directly into safetensors with pre-computed header so RAM stays tiny!
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    flat_items = []
    for sh, s, e, items in spans:
        for a, b, k, shape in items:
            flat_items.append((k, shape, b - a + 1))

    hdr_out = {"__metadata__": {"source": XYLO_REPO, "count": str(tot_n)}}
    off = 0
    offsets = {}
    for k, shape, nb in flat_items:
        hdr_out[k] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [off, off + nb]}
        offsets[k] = off
        off += nb
    hb = json.dumps(hdr_out, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    data_base = 8 + len(hb)

    tmp = OUT + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.truncate(data_base + off)

    def fetch_span(sp):
        sh, s, e, items = sp
        buf = http_range(f"{XYLO_URL}/{sh}", s, e)
        fd = os.open(tmp, os.O_WRONLY)
        try:
            for a, b, k, _ in items:
                os.pwrite(fd, buf[a - s : b - s + 1], data_base + offsets[k])
        finally:
            os.close(fd)
        return len(buf), len(items)

    done_b = done_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for nb, ni in ex.map(fetch_span, spans):
            done_b += nb
            done_n += ni
            if done_n % 40 < ni or done_n == tot_n:
                dt = time.time() - t0
                print(f"  {done_n:3d}/{tot_n} mats ({done_b/1024**3:.2f}/{span_bytes/1024**3:.2f} GiB, {done_b/1024**2/max(dt,1e-3):.1f} MB/s)", flush=True)

    os.replace(tmp, OUT)
    print(f"DONE: {OUT} ({os.path.getsize(OUT)/1024**3:.2f} GiB) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
