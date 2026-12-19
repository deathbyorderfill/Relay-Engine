"""Minimal GGUF reader (own code): header, metadata, tensor table, and numpy dequant of F32/F16/BF16/Q8_0/Q4_K/Q6_K."""
import struct, sys, numpy as np

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
         21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
         39: "MXFP4"}
# (block elements, block bytes)
BLK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q4_K": (256, 144), "Q6_K": (256, 210), "Q5_K": (256, 176),
       "Q3_K": (256, 110), "Q2_K": (256, 84), "MXFP4": (32, 17), "I32": (1, 4)}

class Reader:
    def __init__(self, f):
        self.f = open(f, "rb")
        r = self.f
        assert r.read(4) == b"GGUF", "not a GGUF file"
        self.version, = struct.unpack("<I", r.read(4))
        nt, nkv = struct.unpack("<QQ", r.read(16))
        self.kv = {}
        for _ in range(nkv):
            k = self._str(); t, = struct.unpack("<I", r.read(4)); self.kv[k] = self._val(t)
        self.tensors = {}
        for _ in range(nt):
            name = self._str(); nd, = struct.unpack("<I", r.read(4))
            dims = struct.unpack(f"<{nd}Q", r.read(8 * nd)); t, off = struct.unpack("<IQ", r.read(12))
            self.tensors[name] = (dims, TYPES.get(t, str(t)), off)
        al = self.kv.get("general.alignment", 32)
        p = r.tell(); self.data = (p + al - 1) // al * al
    def _str(self):
        n, = struct.unpack("<Q", self.f.read(8)); return self.f.read(n).decode("utf-8", "replace")
    def _val(self, t):
        r = self.f
        fm = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in fm: return struct.unpack("<" + fm[t], r.read(struct.calcsize(fm[t])))[0]
        if t == 8: return self._str()
        if t == 9:
            at, n = struct.unpack("<IQ", r.read(12))
            v = [self._val(at) for _ in range(n)] if n < 64 or at == 8 else [self._val(at) for _ in range(n)]
            return v if n < 64 else f"<array {n}>"
        raise ValueError(f"kv type {t}")
    def raw(self, name):
        dims, t, off = self.tensors[name]
        n = int(np.prod(dims)); be, bb = BLK[t]
        self.f.seek(self.data + off)
        return np.frombuffer(self.f.read(n // be * bb), dtype=np.uint8), dims, t
    def get(self, name):
        """dequantized float32, shape (dims[-1], ..., dims[0]) i.e. rows x cols as in PyTorch"""
        b, dims, t = self.raw(name)
        x = deq(b, t, int(np.prod(dims)))
        dims = list(dims)
        while len(dims) > 1 and dims[-1] == 1: dims.pop()          # GGUF pads shapes with trailing 1s
        return x.reshape(tuple(reversed(dims)))

def deq(b, t, n):
    if t == "F32": return b.view(np.float32).copy()
    if t == "F16": return b.view(np.float16).astype(np.float32)
    if t == "BF16": return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if t == "Q8_0":
        q = b.reshape(-1, 34); d = q[:, :2].copy().view(np.float16).astype(np.float32)
        return (q[:, 2:].view(np.int8).astype(np.float32) * d).reshape(-1)
    if t == "Q4_K":
        q = b.reshape(-1, 144)
        d = q[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1); dmin = q[:, 2:4].copy().view(np.float16).astype(np.float32).reshape(-1)
        sc, mn = scale_min_k4(q[:, 4:16])
        qs = q[:, 16:144].reshape(-1, 4, 32)                       # 4 chunks of 32 bytes -> 64 values each (low nibbles, then high)
        lo = (qs & 0xF).astype(np.float32); hi = (qs >> 4).astype(np.float32)
        v = np.stack([lo, hi], axis=2).reshape(-1, 8, 32)          # sub-blocks j = 2c (low), 2c+1 (high)
        out = d[:, None, None] * sc[:, :, None] * v - dmin[:, None, None] * mn[:, :, None]
        return out.reshape(-1)
    if t == "Q6_K":
        q = b.reshape(-1, 210)
        ql = q[:, 0:128]; qh = q[:, 128:192]; sc = q[:, 192:208].view(np.int8).astype(np.float32)
        d = q[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(-1)
        out = np.empty((q.shape[0], 256), np.float32)
        for h in range(2):                                           # two halves of 128
            l = ql[:, 64 * h: 64 * h + 64]; hh = qh[:, 32 * h: 32 * h + 32]
            for i4, (lsrc, sh) in enumerate([(l[:, :32] & 0xF, 0), (l[:, 32:] & 0xF, 2), (l[:, :32] >> 4, 4), (l[:, 32:] >> 4, 6)]):
                qv = (lsrc | (((hh >> sh) & 3) << 4)).astype(np.int32) - 32
                pos = 128 * h + 32 * i4
                s = sc[:, 8 * h + 2 * i4 + (np.arange(32) // 16)]        # 16-element scale groups
                out[:, pos:pos + 32] = d[:, None] * s * qv
        return out.reshape(-1)
    raise NotImplementedError(t)

def scale_min_k4(s):
    s = s.astype(np.uint8)
    sc = np.empty((s.shape[0], 8), np.float32); mn = np.empty((s.shape[0], 8), np.float32)
    for j in range(8):
        if j < 4: sc[:, j] = s[:, j] & 63; mn[:, j] = s[:, j + 4] & 63
        else:
            sc[:, j] = (s[:, j + 4] & 0xF) | ((s[:, j - 4] >> 6) << 4)
            mn[:, j] = (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4)
    return sc, mn

if __name__ == "__main__":
    g = Reader(sys.argv[1])
    for k, v in g.kv.items():
        if not (isinstance(v, str) and v.startswith("<array")) or True: print("kv", k, v if not isinstance(v, list) or len(v) < 8 else v[:8])
    for n, (d, t, o) in g.tensors.items(): print("t", n, d, t)
