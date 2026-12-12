# Figures

The share images of the benchmark. All numbers come from a single NVIDIA GPU (exact configuration not disclosed because of infrastructure constraints). Each image ships in four formats:
`png/<name>.png` (1080 px wide), `png/<name>@2x.png` (2160 px), `.svg` (text as outlines) and `.pdf` (fonts embedded).

| image | content | numbers from |
|---|---|---|
| `0_overview_iphone` | one-page overview at iPhone Pro screenshot size (1206 x 2622 px); speed as a multiple of Whisper | all of the below |
| `1_accuracy` | WER on SVQ, code-mixed and audiobooks, paired intervals | `results/xarch/` |
| `1b_no_speech_fairness` | no-speech test and fairness notes | `results/xarch/`, `results/rumble_vs_whisper/` |
| `2_single_request` | batch-1 latency per clip-length group | `results/xarch/`, `results/raw/latency/` |
| `3_many_requests` | throughput and latency under load, like-for-like | `results/serving/like_for_like.json` |
| `4_long_audio` | 3.87 h of audiobooks, wall time, like-for-like | `results/serving/like_for_like.json` |
| `5_summary` | one-table summary (size, WER, no-speech, speed, licence) | all of the above |
| `6_each_at_its_best` | each model's fastest measured setup | `results/serving/best_per_model.json`, `engines/ENGINES.md` |

Regenerate (matplotlib, DejaVu Sans):

```bash
cd figures && python check_layout.py && python make_images.py
```

- `check_layout.py` fails on any overlapping text or text past the side margins in any image. It must print
  `issues: 0`.
- `make_images.py` writes `png/`. The numbers are typed into its `DATA` and `BEST` blocks.
- [JUSTIFICATION.md](JUSTIFICATION.md) traces every claim on the images to its source file, and gives the reason for
  its wording.
- With matplotlib 3.10.8, a rerun reproduces the shipped PNG files byte for byte (each PNG has a fixed zlib level);
  the SVG and PDF files carry no timestamp.
