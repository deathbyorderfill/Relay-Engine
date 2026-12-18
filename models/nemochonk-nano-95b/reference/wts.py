"""mmap access to the NemoChonk checkpoint (numpy, read-only). Our own reference code; nothing from the vLLM fork."""
import json, mmap, struct, os
import numpy as np

MODEL = os.environ.get("NEMO_MODEL", os.path.join(os.environ.get("RELAY_WEIGHTS", os.path.expanduser("~/relay/weights")), "NemoChonk-Nano-95B-A7B-Preview"))
f32 = np.float32


def bf16_round(a):
    """float32 -> nearest-even bfloat16 -> float32."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    u = a.view(np.uint32)
    r = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    out = ((u + r) & np.uint32(0xFFFF0000)).view(np.float32)
    return out.reshape(a.shape)


class Wts:
    def __init__(self, model=MODEL):
        self.maps = []
        self.t = {}
        for i in range(1, 5):
            p = f"{model}/consolidated-{i:05d}-of-00004.safetensors"
            f = open(p, "rb")
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            n = struct.unpack("<Q", m[:8])[0]
            h = json.loads(m[8:8 + n])
            h.pop("__metadata__", None)
            self.maps.append(m)
            for k, v in h.items():
                self.t[k] = (i - 1, 8 + n + v["data_offsets"][0], v["dtype"], v["shape"])
        self.cache = {}

    def has(self, name):
        return name in self.t

    def raw(self, name):
        fi, off, dt, shape = self.t[name]
        n = int(np.prod(shape)) if shape else 1
        if dt == "BF16":
            a = np.frombuffer(self.maps[fi], dtype=np.uint16, count=n, offset=off)
        elif dt == "F32":
            a = np.frombuffer(self.maps[fi], dtype=np.float32, count=n, offset=off)
        elif dt == "U8":
            a = np.frombuffer(self.maps[fi], dtype=np.uint8, count=n, offset=off)
        else:
            raise ValueError(dt)
        return a.reshape(shape), dt

    def f(self, name, keep=True):
        """Tensor as float32 (BF16 widened exactly)."""
        if name in self.cache:
            return self.cache[name]
        a, dt = self.raw(name)
        if dt == "BF16":
            a = (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
        elif dt == "F32":
            a = np.array(a)
        else:
            raise ValueError(f"{name}: {dt} is not a float tensor")
        if keep:
            self.cache[name] = a
        return a

    def u8(self, name):
        return self.raw(name)[0]
