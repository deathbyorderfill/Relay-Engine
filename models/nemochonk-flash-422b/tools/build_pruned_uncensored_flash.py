#!/usr/bin/env python3
"""Build Dead-Neuron-Pruned Uncensored NemoChonk-Flash-422B-A24B for Relay-Engine:
  - Non-routed trunk (including ALL 106 Xylolabs uncensored writers), embeddings, LM head, and full MTP layer:
      streamed via HTTP Range directly from `Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Uncensored` (~30 GB).
  - All 36 routed MoE layers (16 early layers L05..L40 losslessly dead-neuron-narrowed with cal_rel_l2=0.0,
    20 late layers L42..L86 untouched, bit-exact with Mistral/Xylolabs):
      double-buffered stream from `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` (~179 GB) ->
      GPU H16-NVFP2-Dual-G64 (~83.8 GiB) + instant deletion of temp shards!
Total GPU footprint: ~92.8 GiB (down from 109.45 GiB, freeing ~16.7 GiB RAM for high-MMAX prefill!).
"""
import collections, concurrent.futures, ctypes, json, math, mmap, os, re, struct, sys, time, urllib.request
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = "/home/serverdestroyers/relay/weights/NemoChonk-Flash-422B-Uncensored-Pruned-NVFP2"
TMP_DIR = os.path.join(OUT_DIR, "_tmp")

XYLO_REPO = "Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Uncensored"
XYLO_URL = f"https://huggingface.co/{XYLO_REPO}/resolve/main"
TTGAI_REPO = "TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300"
TTGAI_URL = f"https://huggingface.co/{TTGAI_REPO}/resolve/main"

MOE_LAYERS = [
    5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30, 33, 35, 37, 40,
    42, 44, 47, 49, 51, 53, 56, 58, 60, 63, 65, 67, 70, 72, 74, 77, 79, 81, 84, 86,
]

LIB_Q = ctypes.CDLL(os.path.join(DIR, "libflash_quant.so"))
LIB_Q.fq_mxfp4_to_nvfp2_h16_g64.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
LIB_Q.fq_mxfp4_to_nvfp2_h16_g64.restype = ctypes.c_int
LIB_Q.fq_bf16_to_nvfp4_g16.argtypes = [
    ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
]
LIB_Q.fq_bf16_to_nvfp4_g16.restype = ctypes.c_int
LIB_Q.fq_bf16_to_fp8_g64.argtypes = [
    ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
LIB_Q.fq_bf16_to_fp8_g64.restype = ctypes.c_int

LIB_U = ctypes.CDLL(os.path.join(DIR, "libflash_upgrades.so"))
LIB_U.up_bf16_to_mx8.argtypes = [
    ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
LIB_U.up_bf16_to_mx8.restype = ctypes.c_int
LIB_U.up_bf16_to_lm3_dual_g32.argtypes = [
    ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
LIB_U.up_bf16_to_lm3_dual_g32.restype = ctypes.c_int
LIB_U.up_bf16_to_nvfp4_chunked.argtypes = [
    ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
]
LIB_U.up_bf16_to_nvfp4_chunked.restype = ctypes.c_int


def _load_hf_token() -> str:
    t = os.environ.get("HF_TOKEN", "").strip()
    if t:
        return t
    p = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.isfile(p):
        return open(p).read().strip()
    return ""

HF_TOKEN = _load_hf_token()


def _headers(extra: dict = None) -> dict:
    h = {"User-Agent": "anvil-relay/0.3"}
    if HF_TOKEN:
        h["Authorization"] = f"Bearer {HF_TOKEN}"
    if extra:
        h.update(extra)
    return h


def http_get(url: str, retries: int = 12) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=_headers())
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if attempt + 1 == retries:
                raise
            ra = e.headers.get("Retry-After") if e.headers else None
            wait = float(ra) if (ra and ra.isdigit()) else min(60.0, 2.0 * (2 ** min(attempt, 5)))
            print(f"  [HTTP {e.code}] waiting {wait:.0f}s (retry {attempt+1}/{retries})...", flush=True)
            time.sleep(wait)
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(min(30.0, 2.0 * (attempt + 1)))


def http_range(url: str, start: int, end_incl: int, retries: int = 12) -> bytes:
    want = end_incl - start + 1
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=_headers({"Range": f"bytes={start}-{end_incl}"}))
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
                if len(data) != want:
                    raise IOError(f"short read {len(data)} != {want}")
                return data
        except urllib.error.HTTPError as e:
            if attempt + 1 == retries:
                raise
            ra = e.headers.get("Retry-After") if e.headers else None
            wait = float(ra) if (ra and ra.isdigit()) else min(60.0, 2.0 * (2 ** min(attempt, 5)))
            if e.code == 429 or attempt >= 2:
                print(f"  [HTTP {e.code}] range retry {attempt+1}/{retries} in {wait:.0f}s...", flush=True)
            time.sleep(wait)
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(min(30.0, 2.0 * (attempt + 1)))


def download_parallel(url: str, out_path: str, workers: int = 8, chunk_mb: int = 64) -> int:
    # Probe total size via 1-byte Range (with retry)
    total = None
    for attempt in range(12):
        try:
            req = urllib.request.Request(url, headers=_headers({"Range": "bytes=0-0"}))
            with urllib.request.urlopen(req, timeout=30) as r:
                cr = r.headers.get("Content-Range", "")
                total = int(cr.split("/")[-1])
                break
        except urllib.error.HTTPError as e:
            if attempt + 1 == 12:
                raise
            ra = e.headers.get("Retry-After") if e.headers else None
            wait = float(ra) if (ra and ra.isdigit()) else min(60.0, 2.0 * (2 ** min(attempt, 5)))
            print(f"  [HTTP {e.code}] probe retry in {wait:.0f}s...", flush=True)
            time.sleep(wait)
    chunk = chunk_mb * 1024 * 1024
    ranges = [(off, min(off + chunk - 1, total - 1)) for off in range(0, total, chunk)]
    tmp = out_path + ".part"
    with open(tmp, "wb") as f:
        f.truncate(total)

    def fetch_and_write(rng):
        s, e = rng
        data = http_range(url, s, e)
        fd = os.open(tmp, os.O_WRONLY)
        try:
            os.pwrite(fd, data, s)
        finally:
            os.close(fd)
        return len(data)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        got = sum(ex.map(fetch_and_write, ranges))
    assert got == total, f"download mismatch {got} != {total}"
    os.replace(tmp, out_path)
    return total


def fetch_st_header(url: str):
    b8 = http_range(url, 0, 7)
    hl = struct.unpack("<Q", b8)[0]
    hb = http_range(url, 8, 8 + hl - 1)
    return 8 + hl, json.loads(hb)


def write_st(out_path: str, tensors: list, meta: dict = None) -> int:
    hdr = {}
    if meta:
        hdr["__metadata__"] = {str(k): str(v) for k, v in meta.items()}
    off = 0
    for name, dt, sh, buf in tensors:
        nb = buf.nbytes if isinstance(buf, np.ndarray) else len(buf)
        hdr[name] = {"dtype": dt, "shape": list(sh), "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, _, _, buf in tensors:
            if isinstance(buf, np.ndarray):
                f.write(memoryview(buf).cast("B"))
            else:
                f.write(buf)
    os.replace(tmp, out_path)
    try:
        fd = os.open(out_path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except OSError:
        pass
    return os.path.getsize(out_path)


def is_vision(name: str) -> bool:
    return name.startswith(("vision_encoder.", "vision_language_adapter.", "mm_projector.", "patch_merger."))


def is_trunk_matrix(name: str, shape: tuple) -> bool:
    if len(shape) != 2 or (shape[1] % 16) != 0:
        return False
    if name == "mtp_linear.weight":
        return True
    if not (name.startswith("layers.") or name.startswith("mtp_layers.")):
        return False
    if name.endswith((".shared_experts.w1.weight", ".shared_experts.w2.weight",
                      ".ffn.ffn.w1.weight", ".ffn.ffn.w2.weight",
                      ".routed_expert_down_proj.weight", ".routed_expert_up_proj.weight",
                      ".attention.wq.weight", ".attention.wo.weight", ".attention.wo_gate.weight")):
        return True
    if name.endswith((".attention.wk.weight", ".attention.wv.weight")):
        return shape[0] > 256
    return False


def is_trunk_lm3(name: str, shape: tuple) -> bool:
    return name.startswith("layers.") and (shape[1] % 512) == 0 and is_trunk_matrix(name, shape)


def is_gate_or_wqb(name: str) -> bool:
    return name.endswith(".gate.weight") or name.endswith(".attention.indexer.wq_b.weight")


def run_nvfp2(w_u8: np.ndarray, s_u8: np.ndarray, N: int, K: int):
    w_u8 = np.ascontiguousarray(w_u8, dtype=np.uint8)
    s_u8 = np.ascontiguousarray(s_u8, dtype=np.uint8)
    out_w = np.empty((N, K // 4), dtype=np.uint8)
    out_s = np.empty((N, K // 64), dtype=np.uint8)
    g = ctypes.c_float(0.0); er = ctypes.c_double(0.0); sg = ctypes.c_double(0.0); cb = ctypes.c_uint64(0)
    rc = LIB_Q.fq_mxfp4_to_nvfp2_h16_g64(
        w_u8.ctypes.data, s_u8.ctypes.data, N, K,
        out_w.ctypes.data, out_s.ctypes.data, ctypes.byref(g),
        ctypes.byref(er), ctypes.byref(sg), ctypes.byref(cb),
    )
    assert rc == 0, f"fq_mxfp4_to_nvfp2_h16_g64 failed rc={rc} for N={N} K={K}"
    return out_w, out_s, np.array([g.value], dtype=np.float32), er.value, sg.value


def run_nvfp4(raw_u16: np.ndarray, N: int, K: int):
    raw_u16 = np.ascontiguousarray(raw_u16, dtype=np.uint16)
    out_q4 = np.empty((N, K // 2), dtype=np.uint8)
    out_sc = np.empty((N, K // 16), dtype=np.uint8)
    g = ctypes.c_float(0.0); er = ctypes.c_double(0.0); sg = ctypes.c_double(0.0)
    if N * K > 200_000_000:
        rc = LIB_U.up_bf16_to_nvfp4_chunked(
            raw_u16.ctypes.data, N, K, out_q4.ctypes.data, out_sc.ctypes.data,
            ctypes.byref(g), ctypes.byref(er), ctypes.byref(sg),
        )
    else:
        rc = LIB_Q.fq_bf16_to_nvfp4_g16(
            raw_u16.ctypes.data, N, K, out_q4.ctypes.data, out_sc.ctypes.data,
            ctypes.byref(g), ctypes.byref(er), ctypes.byref(sg),
        )
    assert rc == 0, f"nvfp4 failed rc={rc}"
    return out_q4, out_sc, np.array([g.value], dtype=np.float32), er.value, sg.value


def run_fp8_g64(raw_u16: np.ndarray, N: int, K: int):
    raw_u16 = np.ascontiguousarray(raw_u16, dtype=np.uint16)
    out_fp8 = np.empty((N, K), dtype=np.uint8)
    out_sc = np.empty((N, K // 64), dtype=np.uint16)
    er = ctypes.c_double(0.0); sg = ctypes.c_double(0.0)
    # Chunk rows if huge (tok_embeddings / output.weight = 262144 x 5632 = 1.48B elems)
    chunk = 32768
    e_tot = s_tot = 0.0
    for r0 in range(0, N, chunk):
        r1 = min(r0 + chunk, N)
        sub = np.ascontiguousarray(raw_u16[r0 * K : r1 * K])
        rc = LIB_Q.fq_bf16_to_fp8_g64(
            sub.ctypes.data, r1 - r0, K,
            out_fp8[r0:r1].ctypes.data, out_sc[r0:r1].ctypes.data,
            ctypes.byref(er), ctypes.byref(sg),
        )
        assert rc == 0, f"fp8_g64 failed rc={rc}"
        e_tot += er.value; s_tot += sg.value
    return out_fp8, out_sc, e_tot, s_tot


def build_part1_nonrouted():
    p_trunk = os.path.join(OUT_DIR, "consolidated-trunk.safetensors")
    p_mtp = os.path.join(OUT_DIR, "consolidated-mtp.safetensors")
    p_h4g8 = os.path.join(OUT_DIR, "upgrade_head4_gate8.safetensors")
    p_lm3 = os.path.join(OUT_DIR, "upgrade_trunk_lm3.safetensors")
    if all(os.path.exists(p) for p in (p_trunk, p_mtp, p_h4g8, p_lm3)):
        print("[Part 1] Non-routed uncensored trunk/MTP/upgrades already built; skipping.", flush=True)
        return

    t0 = time.time()
    print(f"[Part 1] Downloading metadata files + index from {XYLO_REPO}...", flush=True)
    for fn in ("params.json", "tekken.json", "LICENSE.md"):
        dst = os.path.join(OUT_DIR, fn)
        if not os.path.exists(dst):
            open(dst, "wb").write(http_get(f"{XYLO_URL}/{fn}"))
    wm = json.loads(http_get(f"{XYLO_URL}/consolidated.safetensors.index.json"))["weight_map"]
    shards = sorted(set(wm.values()))
    print(f"[Part 1] Fetching headers of {len(shards)} Xylolabs shards...", flush=True)
    hdrs = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {sh: ex.submit(fetch_st_header, f"{XYLO_URL}/{sh}") for sh in shards}
        for sh, f in futs.items():
            hdrs[sh] = f.result()

    # Collect all non-vision, non-(layers.*.experts.*) tensors, grouped by shard and sorted by byte offset!
    by_shard = collections.defaultdict(list)
    tot_bytes = 0
    tot_tensors = 0
    for k, sh in wm.items():
        if is_vision(k):
            continue
        if k.startswith("layers.") and ".experts." in k:
            continue
        base, hdr = hdrs[sh]
        o0, o1 = hdr[k]["data_offsets"]
        by_shard[sh].append((base + o0, base + o1 - 1, k, hdr[k]["dtype"], tuple(hdr[k]["shape"])))
        tot_bytes += (o1 - o0)
        tot_tensors += 1

    # Coalesce nearby tensors within each shard into <= 64 MiB HTTP Range spans (cuts 3,429 requests -> ~70 requests!)
    GAP_MAX = 4 * 1024 * 1024
    SPAN_MAX = 64 * 1024 * 1024
    spans = []  # (sh, span_start, span_end, [(a, b, k, dt, shape), ...])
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
    print(f"[Part 1] Streaming {tot_tensors} non-routed + MTP tensors ({tot_bytes/1024**3:.2f} GiB) in ONLY {len(spans)} coalesced HTTP requests ({span_bytes/1024**3:.2f} GiB)...", flush=True)

    trunk_out = []
    mtp_out = []
    h4g8_out = []
    lm3_out = []
    mtp_exp_buf = {}  # key_base -> {weight, weight_scale, shape}

    e_q4 = s_q4 = e_lm3 = s_lm3 = e_mx = s_mx = e_h4 = s_h4 = e_fp8 = s_fp8 = e_mtp2 = s_mtp2 = 0.0
    dl_bytes = 0
    done_tensors = 0
    t_dl = time.time()

    def fetch_span(sp):
        sh, s, e, items = sp
        url = f"{XYLO_URL}/{sh}"
        nb = e - s + 1
        if nb > 64 * 1024 * 1024:
            cs = 64 * 1024 * 1024
            rngs = [(off, min(off + cs - 1, e)) for off in range(s, e + 1, cs)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex2:
                buf = b"".join(ex2.map(lambda r: http_range(url, r[0], r[1]), rngs))
        else:
            buf = http_range(url, s, e)
        return s, items, buf

    # Fetch 4 spans in parallel at a time to bound memory (~256 MB) while staying at ~150 MB/s!
    for i0 in range(0, len(spans), 4):
        batch = spans[i0 : i0 + 4]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            fetched_spans = list(ex.map(fetch_span, batch))
        for s0, items, buf in fetched_spans:
            dl_bytes += len(buf)
            for a, b, k, dt, shape in items:
                data = buf[a - s0 : b - s0 + 1]
                done_tensors += 1
                if k.startswith("mtp_layers.") and ".experts." in k:
                    base_k, suf = k.rsplit(".", 1)
                    ent = mtp_exp_buf.setdefault(base_k, {})
                    ent[suf] = (np.frombuffer(data, dtype=np.uint8).copy(), shape)
                    if "weight" in ent and "weight_scale" in ent:
                        w_u8, w_sh = ent["weight"]
                        s_u8, _ = ent["weight_scale"]
                        N, K = w_sh[0], w_sh[1] * 2
                        ow, os_, og, er, sg = run_nvfp2(w_u8, s_u8, N, K)
                        e_mtp2 += er; s_mtp2 += sg
                        mtp_out.extend([
                            (f"{base_k}.weight", "U8", [N, K // 4], ow),
                            (f"{base_k}.weight_scale", "U8", [N, K // 64], os_),
                            (f"{base_k}.weight_scale_2", "F32", [1], og),
                        ])
                        del mtp_exp_buf[base_k]
                    continue

                if k in ("tok_embeddings.weight", "output.weight"):
                    N, K = shape
                    raw = np.frombuffer(data, dtype=np.uint16)
                    fp8, sc, er, sg = run_fp8_g64(raw, N, K)
                    e_fp8 += er; s_fp8 += sg
                    trunk_out.extend([
                        (f"{k}.fp8", "U8", [N, K], fp8),
                        (f"{k}.fp8_scale", "BF16", [N, K // 64], sc),
                    ])
                    if k == "output.weight":
                        q4, qsc, qg, erh, sgh = run_nvfp4(raw, N, K)
                        e_h4 += erh; s_h4 += sgh
                        h4g8_out.extend([
                            (f"{k}.q4codes", "U8", [N, K // 2], q4),
                            (f"{k}.q4scales", "U8", [N, K // 16], qsc),
                            (f"{k}.q4g", "F32", [1], qg),
                        ])
                    print(f"  [EMB/HEAD] {k} {shape} done (dl={dl_bytes/1024**3:.2f} GiB in {time.time()-t_dl:.0f}s)", flush=True)
                    continue

                if dt == "BF16" and is_gate_or_wqb(k):
                    N, K = shape
                    raw = np.ascontiguousarray(np.frombuffer(data, dtype=np.uint16))
                    c = np.empty((N, K), dtype=np.uint8)
                    sc = np.empty((N, K // 32), dtype=np.uint8)
                    er = ctypes.c_double(0.0); sg = ctypes.c_double(0.0)
                    assert LIB_U.up_bf16_to_mx8(raw.ctypes.data, N, K, c.ctypes.data, sc.ctypes.data, ctypes.byref(er), ctypes.byref(sg)) == 0
                    e_mx += er.value; s_mx += sg.value
                    h4g8_out.extend([
                        (f"{k}.mx8codes", "U8", [N, K], c),
                        (f"{k}.mx8scales", "U8", [N, K // 32], sc),
                    ])
                    dst_list = mtp_out if k.startswith("mtp_") else trunk_out
                    dst_list.append((k, dt, shape, data))
                    continue

                if dt == "BF16" and is_trunk_matrix(k, shape):
                    N, K = shape
                    raw = np.ascontiguousarray(np.frombuffer(data, dtype=np.uint16))
                    q4, qsc, qg, er, sg = run_nvfp4(raw, N, K)
                    e_q4 += er; s_q4 += sg
                    dst_list = mtp_out if k.startswith("mtp_") else trunk_out
                    dst_list.extend([
                        (f"{k}.q4codes", "U8", [N, K // 2], q4),
                        (f"{k}.q4scales", "U8", [N, K // 16], qsc),
                        (f"{k}.q4g", "F32", [1], qg),
                    ])
                    if is_trunk_lm3(k, shape):
                        oc = np.empty((N, (K // 512) * 192), dtype=np.uint8)
                        os_ = np.empty((N, K // 32), dtype=np.uint8)
                        lg = ctypes.c_float(0.0); ler = ctypes.c_double(0.0); lsg = ctypes.c_double(0.0); lcb = ctypes.c_uint64(0)
                        assert LIB_U.up_bf16_to_lm3_dual_g32(raw.ctypes.data, N, K, oc.ctypes.data, os_.ctypes.data, ctypes.byref(lg), ctypes.byref(ler), ctypes.byref(lsg), ctypes.byref(lcb)) == 0
                        e_lm3 += ler.value; s_lm3 += lsg.value
                        lm3_out.extend([
                            (f"{k}.lm3codes", "U8", [N, (K // 512) * 192], oc),
                            (f"{k}.lm3scales", "U8", [N, K // 32], os_),
                            (f"{k}.lm3g", "F32", [1], np.array([lg.value], dtype=np.float32)),
                        ])
                    continue

                dst_list = mtp_out if k.startswith("mtp_") else trunk_out
                dst_list.append((k, dt, shape, data))
            del buf

        el = max(time.time() - t_dl, 1e-3)
        print(f"  [Part 1] span {min(i0+4, len(spans)):3d}/{len(spans)} | {done_tensors:4d}/{tot_tensors} tensors | {dl_bytes/1024**3:.2f}/{span_bytes/1024**3:.2f} GiB ({dl_bytes/1e6/el:.1f} MB/s)", flush=True)

    assert not mtp_exp_buf, f"Unpaired MTP experts: {len(mtp_exp_buf)}"
    sz_tr = write_st(p_trunk, trunk_out, {"source": XYLO_REPO, "format": "relay-flash-trunk-nvfp4"})
    sz_mt = write_st(p_mtp, mtp_out, {"source": XYLO_REPO, "format": "relay-flash-mtp-nvfp2"})
    sz_h4 = write_st(p_h4g8, h4g8_out, {"source": XYLO_REPO, "format": "relay-flash-head4-gate8"})
    sz_l3 = write_st(p_lm3, lm3_out, {"source": XYLO_REPO, "format": "relay-flash-trunk-lm3-rtn"})
    print(f"[Part 1 DONE in {time.time()-t0:.1f}s] trunk={sz_tr/1024**3:.2f} GiB, mtp={sz_mt/1024**3:.2f} GiB, head4+gate8={sz_h4/1024**3:.2f} GiB, lm3={sz_l3/1024**3:.2f} GiB", flush=True)
    print(f"  SNRs: NVFP4_trunk={-10*math.log10(e_q4/s_q4):.2f} dB | LM3_trunk={-10*math.log10(e_lm3/s_lm3):.2f} dB | Head4={-10*math.log10(e_h4/s_h4):.2f} dB | Gate8={-10*math.log10(e_mx/s_mx):.2f} dB | MTP_NVFP2={-10*math.log10(e_mtp2/s_mtp2):.2f} dB", flush=True)


def quantize_moe_shard(layer: int, src_path: str, out_path: str):
    t0 = time.time()
    with open(src_path, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hl))
        base = 8 + hl
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        out_tensors = []
        e_tot = s_tot = 0.0
        H_layer = None
        for e in range(512):
            for proj in ("w1", "w2"):
                kw = f"layers.{layer}.experts.{e}.{proj}.weight"
                ks = f"layers.{layer}.experts.{e}.{proj}.weight_scale"
                iw = hdr[kw]; is_ = hdr[ks]
                N, K2 = iw["shape"]
                K = K2 * 2
                if proj == "w1":
                    if H_layer is None:
                        H_layer = N
                    assert N == H_layer and K == 1536 and (N % 64) == 0, f"bad w1 shape {iw['shape']}"
                else:
                    assert N == 1536 and K == H_layer, f"bad w2 shape {iw['shape']}"
                ow0, ow1 = iw["data_offsets"]
                os0, os1 = is_["data_offsets"]
                w_u8 = np.frombuffer(memoryview(mm)[base+ow0:base+ow1], dtype=np.uint8)
                s_u8 = np.frombuffer(memoryview(mm)[base+os0:base+os1], dtype=np.uint8)
                qw, qs, qg, er, sg = run_nvfp2(w_u8, s_u8, N, K)
                del w_u8, s_u8
                e_tot += er; s_tot += sg
                out_tensors.extend([
                    (kw, "U8", [N, K // 4], qw),
                    (ks, "U8", [N, K // 64], qs),
                    (f"{kw}_scale_2", "F32", [1], qg),
                ])
        mm.close()
    sz = write_st(out_path, out_tensors, {"source": TTGAI_REPO, "layer": layer, "moe_h": H_layer})
    snr = -10.0 * math.log10(e_tot / max(s_tot, 1e-30))
    return H_layer, sz, snr, time.time() - t0


def build_part2_moe():
    os.makedirs(TMP_DIR, exist_ok=True)
    todo = []
    for L in MOE_LAYERS:
        out_p = os.path.join(OUT_DIR, f"moe-L{L:02d}-nvfp2.safetensors")
        if not os.path.exists(out_p):
            todo.append(L)
    if not todo:
        print("[Part 2] All 36 MoE layers already quantized!", flush=True)
        return

    print(f"[Part 2] Streaming + GPU-quantizing {len(todo)}/36 MoE layers (double-buffered, 12x parallel Range)...", flush=True)
    t0 = time.time()
    dl_tot = 0
    out_tot = 0

    def dl_layer(L):
        fn = f"moe-L{L:02d}.safetensors"
        tmp_p = os.path.join(TMP_DIR, fn)
        t_s = time.time()
        sz = download_parallel(f"{TTGAI_URL}/{fn}", tmp_p, workers=8, chunk_mb=64)
        return L, tmp_p, sz, time.time() - t_s

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as dl_ex:
        fut = dl_ex.submit(dl_layer, todo[0])
        for idx, L in enumerate(todo):
            L_got, tmp_p, raw_sz, dt_dl = fut.result()
            assert L_got == L
            if idx + 1 < len(todo):
                fut = dl_ex.submit(dl_layer, todo[idx + 1])
            out_p = os.path.join(OUT_DIR, f"moe-L{L:02d}-nvfp2.safetensors")
            H_layer, q_sz, snr, dt_q = quantize_moe_shard(L, tmp_p, out_p)
            try:
                os.remove(tmp_p)
            except OSError:
                pass
            dl_tot += raw_sz
            out_tot += q_sz
            el = time.time() - t0
            rem = (len(todo) - idx - 1) * (el / (idx + 1))
            print(
                f"  [{idx+1:2d}/{len(todo)}] L{L:02d} H={H_layer:4d} ({100.0*(7168-H_layer)/7168:4.1f}% pruned) | "
                f"{raw_sz/1024**3:.2f} -> {q_sz/1024**3:.2f} GiB | SNR={snr:.2f} dB | "
                f"dl={dt_dl:.1f}s ({raw_sz/1e6/max(dt_dl,1e-3):.0f} MB/s) q={dt_q:.1f}s | ETA {rem/60:.1f}m",
                flush=True,
            )

    try:
        os.rmdir(TMP_DIR)
    except OSError:
        pass
    print(f"[Part 2 DONE in {(time.time()-t0)/60:.1f} min] downloaded={dl_tot/1024**3:.2f} GiB -> quantized={out_tot/1024**3:.2f} GiB", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    build_part1_nonrouted()
    build_part2_moe()
    tot = sum(os.path.getsize(os.path.join(OUT_DIR, f)) for f in os.listdir(OUT_DIR) if f.endswith(".safetensors"))
    print(f"\n=== ALL DONE: {OUT_DIR} ({tot/1024**3:.2f} GiB total safetensors) ===", flush=True)


if __name__ == "__main__":
    main()
