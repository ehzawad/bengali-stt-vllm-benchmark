# Test sets

Manifests and rebuild scripts only; no audio is stored in this repository. The frozen utterance lists are
`results/per_utterance/<set>/refs.jsonl` (id, stratum, speaker label, sha1 of the normalised reference, reference word /
character counts; the reference text itself only for SVQ). Builders write audio + manifests under `$DATA_ROOT` and check
them against these lists.

**The test sets themselves are published** at
[huggingface.co/datasets/ehzawad/bengali-stt-benchmark-testsets](https://huggingface.co/datasets/ehzawad/bengali-stt-benchmark-testsets):
audio and reference text wherever the source licence allows it, otherwise ids, source links, hashes and rebuild
scripts. The licence of every config is listed in its
[LICENSES.md](https://huggingface.co/datasets/ehzawad/bengali-stt-benchmark-testsets/blob/main/LICENSES.md). Its ids
are the ids used here.

| set | n | source and licence | in this repo | Hugging Face dataset / rebuild |
|---|---|---|---|---|
| SVQ (5 Bengali units) | 5,300 | [google/svq](https://huggingface.co/datasets/google/svq) 2.0.0 test parquet, CC BY 4.0 | ids, speakers, references, hypotheses | `svq_bengali` (ids + references; audio via its `load_svq.py`); `build/build_svq.py` (exact) |
| code-mixed SPRING-INX | 1,301 | SPRING-INX Bengali R1 / R2 ([R1](https://huggingface.co/datasets/SPRINGLab/SPRING_INX_Bengali_R1), [R2](https://huggingface.co/datasets/SPRINGLab/SPRING_INX_Bengali_R2)), SPRING Lab, IIT Madras, CC BY 4.0 | ids + SPRING-INX utterance id (`manifests/cm_spring_sources.jsonl`), hypotheses, error counts | `codemix_spring`: audio + published references (CC BY 4.0); `build/build_codemix.py` (audio exact) |
| code-mixed lectures | 2,618 | MUCS 2021 Bengali-English blind test, [OpenSLR 104](https://www.openslr.org/104/), CC BY-SA 4.0 | ids, hypotheses, error counts | `codemix_lectures_mucs`: audio + published references (CC BY-SA 4.0); `build/build_codemix.py` (audio exact) |
| SPRING code-mixed test rows | 957 | SPRING-INX R1 / R2 test rows with English words (additional panel) | ids, hypotheses, error counts | not in the dataset; the public bengali-asr-benchmark multiset builder (not scripted here) |
| mixed panel | 1,917 | nine public Bengali corpora | 1,769: ids, hypotheses, error counts; 148 Karya clips removed (below) | `mixed_panel_*`: 1,055 clips with audio + text in four licence configs, 862 ids only (Common Voice, RESPIN, Karya) |
| audiobooks | 4 rec., 3.87 h | 2 Wikimedia Commons readings (CC BY-SA 4.0), 2 YouTube episodes (not redistributable) | URLs, sha256 of original and 16 kHz audio, trim, frozen VAD pieces, frozen scoring spans, book-text sources | `audiobooks_*` (the 2 Commons readings, Pather Panchali text, manifest); `build/build_longform.py` + `longform/README.md` |
| no-speech | 1,099 | 450 MUSAN noise mixes, 250 synthetic room tone, 100 near silence, 299 non-speech stretches of the audiobooks | ids, kinds, durations, MUSAN source names, int16 sha256 of every clip, hypotheses | `no_speech_*`: the 800 noise / room-tone / near-silence clips (CC BY 4.0) and the 150 Commons stretches with audio, 149 YouTube stretches ids only; `build/build_nospeech_subset.py` (the 299 audiobook clips, exact) |
| FLEURS Bengali test (added) | 920 (733 with digit-free references) | [google/fleurs](https://huggingface.co/datasets/google/fleurs) `bn_in` test, CC BY 4.0 | ids, sentence ids, audio sha256, reference sha1, digit flag (`manifests/fleurs_bn_in_test.jsonl`) | not in the dataset; `build/build_fleurs.py` (exact) |
| Kaggle validation subset | 1,418 | Bengali.AI Speech Recognition competition validation split (competition rules apply), audio of their Common Voice twins | ids, hypotheses, error counts | `kaggle_valid_ids_only`; needs the competition data |
| speed workloads | 600 / 200 / 1,200 clips | public test-set clips mixed with mixed_panel clips | ids, buckets, durations, sha256 (`workloads/*.json`) | not in the dataset; `build/build_workloads.py`: duration-matched public substitutes |

Code-mixed references: the published scores use the original transcripts with their Latin-script English words
transliterated into Bengali script by our own conversion step (`kilometre` -> `কিলোমিটার`). These references are
published in the dataset: column `reference` of `codemix_spring` (CC BY 4.0; credit SPRING Lab, IIT Madras,
SPRING-INX) and of `codemix_lectures_mucs` (CC BY-SA 4.0; MUCS 2021, OpenSLR 104; ShareAlike), with the source text in
`transcript_original`. All 3,919 match the pinned `ref_norm_sha1`, and `python tools/codemix_refs_from_hf.py` fetches
them so that `bench/score_accuracy.py` recomputes the published code-mixed WER, CER and intervals from the text (CPU
only). `build/build_codemix.py` still writes the original transcripts into its manifests (`text_original`, also used
as `text`); to score a fresh decode, join the dataset's `reference` by id, or compare with the published hypotheses
(`bench/compare_hyps.py`).

Karya clips removed: 148 clips of the mixed panel come from Karya's sanmati-stories corpus, whose licence (Karya
Public License, KPL BY-NC-SA-FS) does not fit a public release of transcripts. Their rows were removed from every file
in `results/per_utterance/mixed_panel/` (1,769 of 1,917 clips remain). `results/per_utterance/mixed_panel/removed_karya.json` keeps
their ids and the per-model summed error counts, so the published full-panel WER / CER (22.60 / 22.81 / 28.60) are
still recomputed exactly by `bench/score_accuracy.py --check`; their bootstrap intervals are not. The speed workloads
and batch-1 latency runs still list some of these clips by id (ids, durations and timings only, no text or audio).

Speaker labels: SVQ keeps the dataset's speaker ids. For the other sets the bootstrap cluster labels are shipped as
12-hex sha1 digests (the bootstrap only needs them as labels); builders copy them into the manifests by id.
