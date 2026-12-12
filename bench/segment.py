"""Long-form segmentation: audio of any length -> model-input pieces of at most MAX seconds, and stitching back.

Chunkers (all return a list of Piece):
  vad     Silero VAD (open source, MIT) speech regions, packed into pieces of <= max_s that start and end in silence.
          Cuts go into the LONGEST pause of the piece's second half. Silence between pieces is not sent to the model.
          A single speech run longer than max_s (no usable pause) is cut at its quietest 10 ms frame in the last
          40 % of the span, with `overlap_s` of shared audio; the duplicated words are removed when stitching.
          A speech run longer than max_s is first cut at a micro-pause (the lowest VAD probability in its second
          half, if below 0.35) with no overlap; only a run with no dip at all gets the overlapped quiet-frame cut.
  vad_v1  the first version: every over-long run gets the overlapped quiet-frame cut.
  energy  the benchmark harness's current path (asr_core.chunks): 25 s pieces, cut at the quietest frame of the
          2 s before each boundary, no overlap, nothing dropped.
  fixed   naive hard cuts every `max_s` seconds (30 s = the model's input limit), no overlap.

VAD speed: Silero is a stateful RNN over 32 ms frames, so one long file is slow to run frame by frame. The file is
cut into 30.72 s windows (+1.024 s pre-roll each, so the state is warm at the window start) that run as ONE batch
through the model: the number of sequential steps no longer grows with the file length."""
from dataclasses import dataclass

import numpy as np

SR = 16000
FR = 512                    # Silero frame at 16 kHz (32 ms)
FD = FR / SR


@dataclass
class Piece:
    start: float            # seconds in the source
    end: float
    overlap_prev: bool = False   # shares audio with the previous piece (forced cut) -> dedup on stitch
    forced: bool = False


_VAD = {}


def _model():
    if "m" not in _VAD:
        import importlib.util
        import os
        import torch
        torch.set_grad_enabled(False)
        # the same JIT model load_silero_vad(onnx=False) loads, read directly: the package __init__ imports torchaudio,
        # which some envs (the NeMo one) lack
        spec = importlib.util.find_spec("silero_vad")
        path = os.path.join(list(spec.submodule_search_locations)[0], "data", "silero_vad.jit")
        m = torch.jit.load(path, map_location="cpu")
        m.eval()
        _VAD["m"] = m
    return _VAD["m"]


def speech_probs(x, win_frames=960, pre_frames=32, device=None):
    """Per-32-ms speech probability for the whole file, with batched windows (on the GPU when there is one; the
    RNN steps are tiny, so the CPU spends its time in per-step overhead)."""
    import os
    import torch
    device = device or os.environ.get("VAD_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        return _speech_probs(x, win_frames, pre_frames, device)
    except Exception:  # noqa: BLE001  (JIT model on this device failed: fall back to the CPU)
        if device == "cpu":
            raise
        return _speech_probs(x, win_frames, pre_frames, "cpu")


def _speech_probs(x, win_frames, pre_frames, device):
    import torch
    m = _model().to(device)
    n = int(np.ceil(len(x) / FR))
    xp = np.zeros(n * FR, dtype=np.float32); xp[:len(x)] = x
    starts = list(range(0, n, win_frames))
    L = win_frames + pre_frames
    batch = np.zeros((len(starts), L * FR), dtype=np.float32)
    for b, s in enumerate(starts):
        a = max(0, s - pre_frames)
        seg = xp[a * FR:(s + win_frames) * FR]
        off = (pre_frames - (s - a)) * FR          # first window has no pre-roll: left-pad with zeros
        batch[b, off:off + len(seg)] = seg
    xb = torch.from_numpy(batch).to(device)
    m.reset_states()                               # the JIT model re-sizes its state to the batch
    out = []
    for i in range(L):
        out.append(m(xb[:, i * FR:(i + 1) * FR], SR).reshape(-1))
    P = torch.stack(out, dim=1).float().cpu().numpy()            # (windows, L)
    probs = np.concatenate([P[b, pre_frames:] for b in range(len(starts))])[:n]
    return probs


def speech_segments(p, thr=0.5, neg=0.35, min_speech=0.25, min_sil=0.30, pad=0.15, total=None):
    """Silero-style hysteresis on the frame probabilities -> [(start_s, end_s)], padded and merged."""
    segs, trig, st, tend = [], False, 0, None
    for i, v in enumerate(p):
        if v >= thr:
            if not trig:
                trig, st = True, i
            tend = None
        elif trig and v < neg:
            if tend is None:
                tend = i
            if (i - tend) * FD >= min_sil:
                segs.append((st, tend)); trig, tend = False, None
    if trig:
        segs.append((st, tend if tend is not None else len(p)))
    total = total if total is not None else len(p) * FD
    out = []
    for a, b in segs:
        if (b - a) * FD < min_speech:
            continue
        s, e = max(0.0, a * FD - pad), min(total, b * FD + pad)
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _quiet_cut(x, lo, hi):
    """seconds of the quietest 10 ms frame in [lo, hi]."""
    a, b = int(lo * SR), int(hi * SR)
    step = SR // 100
    seg = x[a:b]
    k = len(seg) // step
    if k == 0:
        return (lo + hi) / 2
    env = np.abs(seg[:k * step]).reshape(k, step).mean(axis=1)
    return lo + int(env.argmin()) * step / SR


def _split_long(x, s, e, max_s, overlap_s, p=None, micro=True, neg=0.35):
    """one continuous speech region longer than max_s -> pieces.
    micro=True (default 'vad'): cut at the lowest speech-probability frame in the last half of the span when it is a
    real dip (prob < neg: a pause shorter than min_sil), with NO overlap; only when the span has no dip at all, cut at
    the quietest 10 ms frame with `overlap_s` of shared audio (dedup on stitch).
    micro=False ('vad_v1', the first version): always the quietest-frame cut with overlap."""
    out, cur, first, ov = [], s, True, False
    h = overlap_s / 2
    while e - cur > max_s:
        lo, hi = cur + 0.5 * max_s, cur + max_s - h
        cut = None
        if micro and p is not None:
            a, b = int(lo / FD), int(hi / FD)
            if b > a:
                k = a + int(np.argmin(p[a:b]))
                if p[k] < neg:
                    cut = (k + 0.5) * FD
        if cut is not None:
            out.append(Piece(cur, cut, overlap_prev=ov, forced=True))
            cur, ov = cut, False
        else:
            cut = _quiet_cut(x, cur + 0.6 * max_s if not micro else lo, hi)
            out.append(Piece(cur, cut + h, overlap_prev=ov, forced=True))
            cur, ov = cut - h, True
        first = False
    out.append(Piece(cur, e, overlap_prev=ov, forced=not first))
    return out


def vad_pieces(x, max_s=25.0, overlap_s=1.0, probs=None, micro=True, **kw):
    total = len(x) / SR
    p = speech_probs(x) if probs is None else probs
    segs = speech_segments(p, total=total, **kw)
    units = []                                    # atomic units: speech regions, long ones pre-split
    for s, e in segs:
        units.extend(_split_long(x, s, e, max_s, overlap_s, p, micro) if e - s > max_s else [Piece(s, e)])
    pieces, i = [], 0
    while i < len(units):
        j = i                                     # grow [i..j] while it fits
        while j + 1 < len(units) and not units[j + 1].overlap_prev and units[j + 1].end - units[i].start <= max_s:
            j += 1
        if j + 1 < len(units) and j > i and not units[j + 1].overlap_prev:
            # the next unit does not fit: cut at the longest pause in the second half of [i..j]
            half = units[i].start + 0.5 * max_s
            cands = [k for k in range(i, j) if units[k].end >= half]
            if cands:
                k = max(cands, key=lambda k: units[k + 1].start - units[k].end)
                if units[k + 1].start - units[k].end > units[j + 1].start - units[j].end:
                    j = k
        pieces.append(Piece(units[i].start, units[j].end, overlap_prev=units[i].overlap_prev,
                            forced=any(u.forced for u in units[i:j + 1])))
        i = j + 1
    return pieces, {"speech_regions": len(segs), "speech_s": round(sum(e - s for s, e in segs), 2),
                    "forced_cuts": sum(1 for u in units if u.overlap_prev),
                    "micro_pause_cuts": sum(1 for k in range(1, len(units)) if units[k - 1].forced and not units[k].overlap_prev
                                            and abs(units[k].start - units[k - 1].end) < 1e-9)}


def energy_pieces(x):
    import sys
    sys.path.insert(0, _bench_dir())
    import asr_core
    ps, forced = asr_core.chunks(x)
    out, t = [], 0
    for q in ps:
        out.append(Piece(t / SR, (t + len(q)) / SR)); t += len(q)
    return out, {"forced_cuts": forced}


def fixed_pieces(x, max_s=30.0):
    total = len(x) / SR
    out, t = [], 0.0
    while t < total:
        out.append(Piece(t, min(total, t + max_s))); t += max_s
    if len(out) > 1 and out[-1].end - out[-1].start < 0.3:     # fold a sub-0.3 s tail back
        out[-2] = Piece(out[-2].start, out[-1].end); out.pop()
    return out, {"forced_cuts": len(out) - 1}


def _bench_dir():
    import os
    return os.environ.get("BENCH_REPO") or os.path.dirname(os.path.abspath(__file__))


def make_pieces(x, chunker="vad", max_s=None, **kw):
    if chunker == "vad":
        return vad_pieces(x, max_s=max_s or 25.0, **kw)
    if chunker == "vad_v1":
        return vad_pieces(x, max_s=max_s or 25.0, micro=False, **kw)
    if chunker == "energy":
        return energy_pieces(x)
    if chunker == "fixed":
        return fixed_pieces(x, max_s=max_s or 30.0)
    raise ValueError(chunker)


def _overlap_k(left, right, kmax=10):
    for k in range(min(kmax, len(left), len(right)), 0, -1):
        if left[-k:] == right[:k] and (k >= 2 or len(right[0]) >= 3):
            return k
    return 0


def stitch(texts, pieces):
    """join piece texts; drop words duplicated across a forced-cut overlap."""
    out, dropped = [], 0
    for t, pc in zip(texts, pieces):
        w = t.split()
        if pc.overlap_prev and out:
            k = _overlap_k(out, w); w = w[k:]; dropped += k
        out += w
    return " ".join(out), dropped
