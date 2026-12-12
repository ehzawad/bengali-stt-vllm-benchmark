"""Audio input: any file format -> 16 kHz mono float32, decoded and resampled ONCE per file (client side).

- WAV / FLAC / OGG-Vorbis / AIFF: soundfile (libsndfile).
- Everything else (mp3, m4a/aac, opus, webm, mp4/mkv video, ...): PyAV (FFmpeg libraries bundled in the wheel, so no
  ffmpeg binary is needed on the host).
- Downmix: the benchmark harness rule (asr_core.downmix): channel mean, or the loudest channel if the mean cancels.
- Resample: soxr 'HQ' only when the source rate is not 16 kHz (the same resampler librosa uses in the harness).
- PCM16 sources come back as int16 / 32768, so slicing and re-encoding a piece is bit-exact."""
import numpy as np
import soundfile as sf

SR = 16000


def downmix(a):
    """a: (frames, channels) float32 -> mono, harness rule."""
    if a.ndim == 1 or a.shape[1] == 1:
        return a.reshape(-1), None
    per = np.sqrt((a.astype(np.float64) ** 2).mean(axis=0))
    mixed = a.mean(axis=1)
    mrms = float(np.sqrt((mixed.astype(np.float64) ** 2).mean()))
    best = int(per.argmax())
    if per[best] > 0 and mrms < 0.5 * float(per[best]):
        return a[:, best], f"channels cancelled on downmix; used channel {best} of {a.shape[1]}"
    return mixed, None


def resample(x, sr):
    if sr == SR:
        return x
    import soxr
    return soxr.resample(np.ascontiguousarray(x, dtype=np.float32), sr, SR, quality="HQ").astype(np.float32)


def _read_av(path):
    import av
    with av.open(str(path)) as c:
        st = next(s for s in c.streams if s.type == "audio")
        sr = st.codec_context.sample_rate or st.rate
        # decode to float planar at the native rate and layout; resampling is soxr's job (harness-consistent)
        rs = av.AudioResampler(format="fltp", layout=st.codec_context.layout.name, rate=sr)
        chunks = []
        for fr in c.decode(st):
            for o in rs.resample(fr):
                chunks.append(o.to_ndarray())
        for o in rs.resample(None):
            chunks.append(o.to_ndarray())
    a = np.concatenate(chunks, axis=1).T.astype(np.float32)        # (frames, channels)
    return a, sr


def load_audio(path):
    """-> (mono float32 16 kHz, info dict)."""
    info = {"path": str(path)}
    try:
        si = sf.info(str(path))
        dtype = "int16" if si.subtype == "PCM_16" else "float32"
        a, sr = sf.read(str(path), dtype=dtype, always_2d=True)
        if dtype == "int16":
            a = a.astype(np.float32) / 32768.0
        info.update(reader="soundfile", format=si.format, subtype=si.subtype)
    except Exception:  # noqa: BLE001  (libsndfile cannot read it: compressed/container formats)
        a, sr = _read_av(path)
        info.update(reader="pyav")
    info.update(orig_sr=int(sr), channels=int(a.shape[1]))
    x, note = downmix(a)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if note:
        info["downmix_note"] = note
    x = resample(x, int(sr))
    info["seconds"] = round(len(x) / SR, 3)
    return x, info
