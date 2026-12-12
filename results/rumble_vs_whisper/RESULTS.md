# Rumble-2-Flash-bn vs Tugstugi Whisper-medium

Two-model detail report. It holds the Whisper decoding variants, the Kaggle validation appendix and an additional
11-set panel. The three-model headline tables are in [../xarch/SUMMARY.md](../xarch/SUMMARY.md).

- Rumble = `ehzawad/Rumble-2-Flash-bn` (423.4 M parameters, bf16). Tugstugi = `bengaliAI/tugstugi_bengaliai-asr_whisper-medium`
  (revision `da605cc1`, 763.9 M parameters, fp32 file; winner of the Bengali.AI Speech Recognition Kaggle competition).
  Regional variant: `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium` (revision `76cce9a8`).
- Every number is from a single NVIDIA GPU (exact configuration not disclosed because of infrastructure constraints). Accuracy decodes use one harness for every model (`bench/decode_accuracy.py`:
  identical 25-s pieces), the frozen `bnnorm` scorer, view D (the >= 4-copy n-gram collapse applied to EVERY model), and
  the paired stratified cluster bootstrap (10,000 draws). diff = Tugstugi - Rumble WER (positive = Rumble better).
- Files: [TUG_SCORES.json](TUG_SCORES.json) (accuracy), [TUG_SPEED.json](TUG_SPEED.json) (earlier offline speed harness),
  [TUG_LONGFORM_gpu.json](TUG_LONGFORM_gpu.json).
- The Kaggle competition's TEST labels are not public, so the competition's own VALIDATION split is used.

## 1. Engines and settings

| model / engine | precision | decoding | cap |
|---|---|---|---|
| Rumble, vLLM 0.34 | bf16 | greedy, model-card prompt | ceil(1.313 (4 + 5.025 s)) |
| Tugstugi, vLLM 0.34 | bf16 (vLLM downcast) | greedy, sot/bn/transcribe/notimestamps | 444 new tokens |
| Tugstugi, faster-whisper 1.2.1 / CT2 4.9.1 | fp16 | greedy or beam 4, temperature 0, no VAD | 444 new tokens |
| Tugstugi, HF transformers 5.22 (Kaggle recipe) | fp32 | beam 4, max_length 260, fix_repetition(8) | clips <= 20 s |

- The 1st-place notebook: HF pipeline, 20.1-s chunks, batch 4, beam 4, max_length 260, fix_repetition(8), then a
  punctuation model (it only adds । , ? which the scorer strips). The HF-recipe run (`bench/decode_whisper_hf.py`) is a
  faithfulness check on Kaggle validation and SVQ bn_bd clean (clips <= 20 s = one notebook window each).
- Tugstugi writes numbers as words: 0 hypotheses with a digit on any set (Rumble also 0).

## 2. Test sets

| set (n) | role |
|---|---|
| SVQ test, 5 units (5,300) | headline |
| code-mixed SPRING-INX (1,301) | headline |
| long-form readings (4 rec., 3.87 h) | headline |
| no-speech (1,099) | headline |
| Kaggle valid, his validation list (1,418) | Kaggle appendix |
| 11 benchmark sets (10,291 cleaned) | additional |
| mixed panel / MUCS blind / SPRING code-mixed | additional |

## 3. Accuracy, headline sets (WER %)

| set (n) | Rumble | Tug greedy vLLM | Tug beam 4 CT2 |
|---|---|---|---|
| SVQ pooled (5,300) | 16.97 | 18.25 | 18.26 |
| code-mixed SPRING-INX (1,301) | 26.85 | 33.30 | 32.93 |

| set | greedy - Rumble [95 %] | beam 4 - Rumble [95 %] |
|---|---|---|
| SVQ pooled | +1.28 [+0.81, +1.79] | +1.29 [+0.81, +1.79] |
| code-mixed SPRING-INX | +6.45 [+5.27, +7.61] | +6.08 [+4.98, +7.21] |

CER %: SVQ 5.07 / 5.53 / 5.52; code-mixed 10.49 / 14.97 / 14.79 (Rumble / greedy / beam 4).

| SVQ unit (n) | Rumble | Tug greedy vLLM | greedy - Rumble [95 %] |
|---|---|---|---|
| bn_bd background speech (1,202) | 16.39 | 18.17 | +1.78 [+1.12, +2.61] |
| bn_bd clean (1,183) | 15.61 | 16.70 | +1.09 [+0.11, +2.42] |
| bn_bd media noise (841) | 18.62 | 20.40 | +1.78 [+0.79, +3.01] |
| bn_bd traffic noise (893) | 17.50 | 18.67 | +1.16 [-0.39, +2.89] |
| bn_in clean (1,181) | 17.35 | 18.05 | +0.70 [-0.06, +1.44] |

- Other Tugstugi variants, SVQ pooled: faster-whisper greedy 18.32 (+1.35 [+0.87, +1.87]); HF Kaggle recipe on bn_bd
  clean 16.61 vs Rumble 15.61 (+1.00 [+0.00, +2.30]); regional model 23.75 (+6.78).
- SVQ without the 344 digit references (4,956): Rumble 14.58, greedy 15.79 (+1.21 [+0.69, +1.76]).
- No loops, empty outputs, failures or cap hits for any model on these sets.

### Long-form audiobooks (4 recordings, 3.87 h; identical frozen VAD pieces)

The three-model long-form claim uses the existing decodes in [../xarch/SUMMARY.md](../xarch/SUMMARY.md): Rumble 20.01,
Voxtral-Mini-Slim-bn 18.62, Whisper vLLM 20.38, Whisper CT2 beam 4 20.27 WER (accuracy-decode rows). With 4 recordings
there is no three-model interval. This two-model report used a separate Rumble long-form decode (same pieces, same
scorer): Rumble 20.10, greedy 20.38 (+0.28 [-0.32, +0.75]), beam 4 20.27 (+0.16 [-0.33, +0.67]); CER 5.13 / 5.14 / 5.12.
The bootstrap here is over recordings and pieces of only 4 files: read it as "a tie", not as a precise interval.
- Other chunkers (greedy vLLM): fixed 30-s cuts 28.32 vs Rumble 21.05 (Whisper loses words at hard cuts, +7.28
  [+5.40, +9.82]); energy chunker 20.90 vs 20.38 (+0.52 [+0.07, +1.22]). Piece counts identical for both models.

## 4. No-speech (1,099 clips: noise 450, room tone 250, near silence 100, audiobook non-speech 299)

| model / setting | non-empty | % |
|---|---|---|
| Rumble | 0 / 1,099 | 0.0 |
| Tugstugi greedy vLLM | 1,099 / 1,099 | 100.0 |
| Tugstugi faster-whisper greedy / beam 4 | 1,099 / 1,099 | 100.0 |
| Tugstugi beam 4 + faster-whisper default no-speech gate | 1,099 / 1,099 | 100.0 |

- Tugstugi writes fluent Bengali sentences on noise (mean 5.7 words). Its no_speech probability is 0.00 on every clip,
  so faster-whisper's gate (0.6 / -1.0) cannot fire.
- Regional model: emits the tag '<>' on 1,071 clips; 26 / 1,099 (2.4 %) contain words after removing '<...>' tags.

## 5. Appendix: Kaggle competition validation split (WER %)

| subset (n) | Rumble | Tug greedy vLLM | Tug HF Kaggle recipe |
|---|---|---|---|
| his validation list (1,418) | 9.49 | 9.10 | 8.96 |

| subset | greedy - Rumble [95 %] | HF recipe - Rumble [95 %] |
|---|---|---|
| his validation list | -0.39 [-0.88, +0.10] | -0.52 [-0.99, -0.05] |

- faster-whisper beam 4: 9.26 (-0.22, interval covers 0). CER: Rumble 2.05, greedy 2.06.
- Read Common Voice speech.

## 6. Additional panel (not in the headline)

| set (cleaned n) | Rumble | Tug greedy vLLM | diff [95 %] |
|---|---|---|---|
| FLEURS test (733) | 12.20 | 14.00 | +1.81 [+1.09, +2.54] |
| SUBAK.KO (712) | 6.74 | 16.48 | +9.74 [+8.93, +10.60] |
| BanSpeech (928) | 20.12 | 21.91 | +1.79 [+0.76, +2.82] |
| Common Voice 17 (1,000) | 10.81 | 10.20 | -0.61 [-1.23, +0.01] |
| Ben-10 (1,000) | 59.95 | 74.78 | +14.82 [+13.70, +15.89] |
| Vaani (1,000) | 18.33 | 26.36 | +8.03 [+7.00, +9.05] |
| SPRING-INX R1 (1,000) | 34.96 | 40.15 | +5.18 [+4.50, +5.89] |
| SPRING-INX R2 (1,000) | 33.97 | 39.73 | +5.76 [+5.04, +6.48] |
| Kathbath known (1,000) | 11.23 | 9.70 | -1.53 [-2.20, -0.86] |
| Kathbath unknown (1,000) | 10.78 | 9.89 | -0.89 [-1.54, -0.25] |
| IndicVoices conv. (918) | 12.94 | 24.52 | +11.58 [+10.58, +12.61] |
| average of 11 | 21.09 | 26.16 | +5.06 [+4.81, +5.31] |

- mixed panel (1,917): 22.60 vs 28.60 (+6.00 [+4.99, +6.96]); MUCS blind (2,618): 23.18 vs 26.94 (+3.75 [+1.79, +5.75]);
  SPRING code-mixed (957): 27.35 vs 33.87 (+6.52 [+5.92, +7.78]).
- Regional model on the same panel: average 28.13; Ben-10 60.97 vs Rumble 59.95 (+1.01 [+0.15, +1.86]).

## 7. Speed: earlier offline harness (superseded for public claims)

Batch-1 latency here agrees with the three-model benchmark (Rumble 80.7 ms/clip, Whisper vLLM 284.9 ms = 3.53x
[3.48, 3.58], faster-whisper greedy 504.1 ms = 6.25x, faster-whisper beam 4 654.6 ms = 8.12x; 600-clip workload,
8 ABBA blocks, fresh engine per run).

The batched numbers of this earlier harness (one process, `LLM.generate` over 64 / 256 clips: Rumble 890 audio-s/s vs
Whisper vLLM 280, 3.2x; faster-whisper batch 64: 112) are NOT used as public claims. The many-users claim comes from
the server benchmark (OpenAI-compatible vLLM server, closed loop, 2 API servers + renderer workers). In its published
like-for-like run ([../serving/like_for_like.json](../serving/like_for_like.json): `--max-num-batched-tokens 8192` and the
soundfile-decode plugin for every model) Whisper reaches 321.1 audio-s/s and Rumble 1,497.5 (4.7x) at 256 requests;
the first server runs (Whisper 279.5, Rumble 1,569, 5.6x) used vLLM's default batch budget and are superseded. The
likely cause of the gap to this offline harness is that it preprocesses audio in a single process while the server
parallelises it across workers; this is NOT verified.

## 8. Size and memory

| model | params | file | GPU memory |
|---|---|---|---|
| Rumble (bf16) | 423.4 M | 0.85 GB | 0.81 GiB weights (vLLM) |
| Tugstugi Whisper-medium | 763.9 M | 3.06 GB fp32 (1.53 GB fp16) | 1.42 GiB weights (vLLM, bf16) |
| Tugstugi, CTranslate2 fp16 | 763.9 M | 1.53 GB | card peak 2.45 GB batch 1 |

vLLM reserves 0.85 of the card for any model by construction (cache pool), so its whole-card peak is not a model
requirement.

## 9. Summary

- Rumble-2-Flash-bn is ahead on every headline measurement: SVQ (-1.3 WER, interval excludes 0), the code-mixed SPRING-INX
  set (-6.1 to -6.5 WER), no-speech (0 % vs 100 % invented sentences), batch-1 latency (3.5x faster than the same
  Whisper on vLLM, 6-8x vs faster-whisper) and size (0.55x the parameters).
- Long-form audiobooks are a tie (intervals cover 0).
- Tugstugi is ahead only on read Common Voice speech from the Kaggle validation split: -0.2 to -0.5 WER;
  only the fp32 Kaggle recipe on his validation list is significant (-0.52 [-0.99, -0.05]). He is also ahead on the
  additional Kathbath sets and Common Voice 17.
- Decoding choice barely matters for Tugstugi: greedy vLLM, faster-whisper greedy / beam 4 and the fp32 Kaggle recipe are
  within 0.3 WER of each other on every set.
