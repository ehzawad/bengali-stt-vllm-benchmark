"""vLLM 0.34 general plugin: the /v1/audio/transcriptions endpoint decodes uploads with soundfile.

vLLM 0.34's transcription endpoint (vllm/entrypoints/speech_to_text/base/serving.py) calls
vllm.multimodal.media.audio.load_audio() without a backend, which means "auto": torchcodec first, then soundfile. The
--media-io-kwargs audio_backend setting does not reach this call. When the FFmpeg libraries torchcodec needs cannot be
loaded, every request retries loading them, logs a warning and only then falls back to soundfile. This plugin makes
backend=None mean "soundfile" at that one call site; an explicit backend and every other code path are untouched.
Waveforms are bit-identical to the default fallback. Details and measurements: README.md next to this file."""
import functools
import logging

log = logging.getLogger("vllm_sf_transcription")


def register():
    try:
        import vllm.entrypoints.speech_to_text.base.serving as S
    except Exception as e:  # noqa: BLE001
        log.warning("vllm_sf_transcription: transcription module not importable here (%r); nothing patched", e)
        return
    orig = S.load_audio
    if getattr(orig, "_sf_transcription", False):     # plugins can be loaded more than once per process
        return

    @functools.wraps(orig)
    def load_audio(path, *args, backend=None, **kw):
        return orig(path, *args, backend=backend or "soundfile", **kw)

    load_audio._sf_transcription = True
    S.load_audio = load_audio
    log.warning("vllm_sf_transcription: transcription load_audio now defaults to backend=soundfile")
