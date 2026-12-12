# sf_transcription: soundfile decode on vLLM 0.34's transcription endpoint

A small vLLM general plugin (one wrapped function). The published like-for-like and best-per-model server runs load it for every model.

## The bug it works around

- Whisper and Voxtral are served on `/v1/audio/transcriptions`. In vLLM 0.34 that endpoint
  (`vllm/entrypoints/speech_to_text/base/serving.py`) calls `vllm.multimodal.media.audio.load_audio()` without a
  `backend`. That means `"auto"`: torchcodec first, then soundfile, then PyAV.
- The server flag `--media-io-kwargs '{"audio": {"audio_backend": "soundfile"}}'` only reaches the chat / multimodal
  path. Rumble uses that path, so Rumble was never affected.
- When the FFmpeg libraries that torchcodec needs cannot be loaded, every transcription request retries loading them,
  logs `torchcodec unavailable (...); falling back to soundfile/PyAV.`, and only then decodes with soundfile. The
  benchmark environment has no system FFmpeg, so without the plugin the server logs hold about 4,000-4,700 of
  these warnings per Whisper or Voxtral session, and none for Rumble.

Cost, measured on CPU with vLLM 0.34's `load_audio` called the way the endpoint calls it: the 1,200 clips of the
users-at-once workload, one thread, 3 passes.

| decode path | ms per clip |
|---|---|
| default, no FFmpeg (the benchmark setup) | 53.5 (44-70 per pass) |
| default, FFmpeg 8.0 libraries loadable (torchcodec) | 8.1 |
| soundfile, explicit (this plugin) | 0.73 |

- The waveforms are bit-identical on all three paths: the plugin changes speed, not input.
- The retry cost depends on file-system latency, because it comes from failed library lookups.
- On the server it ran in the API servers' decode pool, so it mostly slowed requests at low load. Same job, same
  GPU, one session each at N = 1 user: Whisper 41.2 -> 43.4 audio-s/s and Slim Voxtral 62.4 -> 71.2 audio-s/s with the
  plugin. At N = 256 the GPU is the limit and the peak does not change (Whisper 324.7 vs 321.1, Slim Voxtral 335.9 vs
  329.6, within session noise). Source: `results/serving/like_for_like.json` (`same_job_8192_no_plugin` vs
  `published`).

## What it changes

- Only that one call site, and only when no backend is given: `backend=None` becomes `backend="soundfile"`.
- An explicit backend is passed through unchanged, and every other code path is untouched.
- soundfile reads WAV, FLAC, OGG and (libsndfile >= 1.1) MP3. Container formats such as MP4, M4A and WebM still need
  FFmpeg, so don't use the plugin for those uploads. The benchmark clients always send 16 kHz PCM16 WAV.

At startup every process that loads it logs
`vllm_sf_transcription: transcription load_audio now defaults to backend=soundfile`, and the torchcodec warnings stop.

## How the benchmark loads it

`bench/launch_server.sh` puts this folder on `PYTHONPATH` (the default, `SF_PLUGIN=1`). vLLM finds the plugin through
the `vllm.general_plugins` entry point in `vllm_sf_transcription-0.1.0.dist-info/`, so nothing has to be installed.
That is how the published runs loaded it. `SF_PLUGIN=0` leaves it out: that is the setup of the first, superseded
server runs.

Or install it into a vLLM environment:

```bash
pip install bench/plugins/sf_transcription
```

An installed plugin loads in every vLLM process of that environment. To switch it off there, set `VLLM_PLUGINS=` to
an empty value, which loads no general plugins at all.

## Check

On a CPU machine with vLLM 0.34.0, putting this folder on `PYTHONPATH` and calling
`vllm.plugins.load_general_plugins()` patches the endpoint's `load_audio`. 50 synthetic PCM16 WAV clips decoded
bit-identically through the patched and the default path, in 0.8 ms per clip vs 72 ms with no FFmpeg present.
