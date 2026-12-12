# Environments and models

- `requirements-vllm.txt`: the vLLM 0.34 environment (all vLLM runs); `freeze-vllm.txt` is its full package list.
- `requirements-fwhisper.txt`: the faster-whisper / CTranslate2 environment (CPU torch); `freeze-fwhisper.txt`.
- `requirements-score.txt`: CPU-only scoring and verification.
- `download_models.sh`: pinned Hugging Face revisions of the six model folders + the CTranslate2 conversion;
  `model_sha256.txt`: sha256 of the benchmarked weight files.

Model revisions (the `main` commit when this repository was written; the benchmarked weights are pinned by `model_sha256.txt`): Rumble-2-Flash-bn `06b93163`, Rumble-2-Flash-bn-FP8 `b0c03ccd`, Voxtral-Mini-Slim-bn `7c40fbfc`,
Voxtral-Mini-Slim-bn-NVFP4 `f5f4625c`, tugstugi_bengaliai-asr_whisper-medium `da605cc1`.
GPU used: a single NVIDIA GPU (exact configuration not disclosed because of infrastructure constraints); CUDA 13.2 driver API, PyTorch cu130 wheels.

`requirements-ctc.txt`: the CTC decoders and the FLEURS builder (REPRODUCE.md section 7).
