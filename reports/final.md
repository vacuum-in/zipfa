# zipfa: final report

Zipformer CTC forced-alignment models of about 9.7M parameters each, exported to ONNX and run by the numpy aligner in `zipfa/`.
- **latin:** English, trained on LibriSpeech 960 h.
- **cyrillic:** Ukrainian, trained on `speech-uk/cv22` (97.5 h), starting from the Latin encoder.
- **latin_priors:** the Task 13 experiment, the Latin model trained with label priors at scale 0.3.
- **latin_fixed:** the Latin model retrained on 2026-11-20/21 with the CTC gradient fix (Caveat 1). Same data, settings and size as `latin`. **This is the English model to use.**
- **french:** French, trained on Multilingual LibriSpeech French (1,077 h), starting from `latin_fixed`, with the same Latin alphabet (accents folded). See "The French model".

Every number below comes from the JSON files in `reports/`. Per-task details are in `PROGRESS.md`.

## Models

| model | parameters | full-precision MB | quantised MB | word boundary error, ms | yardstick word boundary error, ms | junction pass rate | character error rate | real-time factor (quantised) |
|---|---|---|---|---|---|---|---|---|
| latin | 9,715,473 | 46.95 | 19.36 | 47.60 | 54.58 | 1.000 | 0.0281 | 0.00803 |
| cyrillic | 9,719,526 | 46.97 | 19.37 | | | 0.995 | 0.0269 | 0.00797 |
| latin_priors | 9,715,473 | 46.95 | 19.36 | 54.25 | 54.58 | 1.000 | 1.0000 * | 0.00819 |
| **latin_fixed** | 9,715,473 | 46.95 | 19.36 | **46.47** | 54.58 | 1.000 | 0.0284 | 0.00823 |
| french | 9,715,473 | 46.95 | 19.36 | | | 0.975 | 0.0533 | same graph as latin_fixed |

How the columns were measured:
- **Word boundary error:** LibriSpeech test_clean, 1,000 utterances, against Montreal Forced Aligner timings. No reference word timings exist for Ukrainian or for MLS French, so those cells are empty.
- **Yardstick:** `facebook/wav2vec2-base-960h`, run through the same aligner on the same utterances.
- **Junction pass rate:** 200 pairs of clips joined by 0.3 s of silence, with a 0.10 s tolerance.
- **Character error rate:** greedy decoding.
- **Real-time factor:** quantised model, one CPU thread, median of 20 runs.

\* The priors model's CER of 1.0 is a measurement artefact, not a training failure.
- **Why:** the model was trained on prior-adjusted scores, so its raw outputs are blank on every frame, and `eval_junction.py` decodes the raw outputs.
- **With the priors applied:** greedy CER is 0.250 on 100 lines. That is a much weaker recogniser than the standard model (0.028).
- **Alignment is unaffected,** because it uses the adjusted scores.

The quantised models lose almost no accuracy.

| model | full-precision | quantised |
|---|---|---|
| latin, word boundary error | 47.60 ms | 47.60 ms |
| cyrillic, junction pass rate | 0.995 | 0.995 |
| cyrillic, CER | 0.0269 | 0.0267 |
| latin_priors, word boundary error | 54.25 ms | 56.85 ms |
| latin_fixed, word boundary error | 46.47 ms | 46.50 ms |
| french, junction pass rate | 0.975 | 0.970 |
| french, CER | 0.0533 | 0.0534 |

## The retrained Latin model (`latin_fixed`)

| | latin (before the fix) | latin_fixed | change |
|---|---|---|---|
| final validation loss, epoch 30 | 0.0473 | 0.0471 | −0.5% |
| dev_clean word boundary error, before calibration | 57.34 ms | 53.30 ms | −7.0% |
| calibrated time offset | 0.04 s | 0.03 s | |
| test_clean word boundary error | 47.60 ms | **46.47 ms** | −2.4% |
| test_clean within 50 ms | 67.5% | **68.8%** | +1.3 points |
| test_clean word boundary error, quantised | 47.60 ms | **46.50 ms** | −2.3% |
| ratio to the wav2vec2-base yardstick | 0.872 | **0.851** | |
| junction pass rate / mean error | 1.000 / 0 ms | 1.000 / 0 ms | same |
| greedy CER (junction clips) | 0.0281 | 0.0284 | same within noise |

- **Training:** identical settings to `latin` (`data/run_latin_fixed.sh`), 30 epochs, export at epoch 30 averaged over 10.
- **One interruption:** the GPU hit a hardware/driver fault (kernel Xid 69 and 32, `CUDA error: unspecified launch failure`) at 23:52 during epoch 25. The run was resumed once from `epoch-24.pt` with no other change (`data/run_latin_fixed_resume.sh`), losing about 8 minutes of training.
- **Size of the gain:** small but consistent on every timing measure; recognition (CER) is unchanged. The gradient bug mostly hurt short-target batches, which are a minority of LibriSpeech, so a large change was not expected.
- **Long audio:** exported with the long-audio fix; `tests/test_model_long.py` passes on it.

## The French model (`french`)

- **Data:** Multilingual LibriSpeech French (`facebook/multilingual_librispeech`, config `french`, CC BY 4.0): train 258,213 clips (1,076.7 h), its dev split (2,416 clips, 10.1 h) for validation, its test split (2,426 clips) for evaluation. Text uses the 31-token Latin alphabet: `zipfa.text` folds accents (é → e) and drops hyphens. No new tokens, so the English output layer carried over.
- **Training:** 20 epochs, base learning rate 0.02, initialised from `latin_fixed` epoch 30 (encoder, embedding and output layer: 557 tensors; `data/run_fr_train.sh`). No nan losses and no interruptions; about 39 minutes per epoch on 1,077 h. Validation loss: 0.154 after epoch 1, 0.071 after 10, **0.064** after 20.
- **Export:** epoch 20 averaged over 7, with the long-audio fix. Time offset 0.03 s, copied from `latin_fixed`: MLS has no reference word timings, so it could not be calibrated (the same as for Cyrillic).

Junction test (200 pairs from the MLS French test split, 0.3 s silence, 0.10 s tolerance) and greedy CER on the same 400 clips:

| | junction pass rate | mean junction error | greedy CER |
|---|---|---|---|
| **french** | **0.975** | **13.6 ms** | **0.053** |
| french, quantised | 0.970 | 14.4 ms | 0.053 |
| latin_fixed (English model) on the same audio | 0.975 | 76.2 ms | 0.512 |
| MMS_FA (evaluation only) | 0.980 | 51.0 ms | |

- **Targets:** both meet the Task 9/12 targets (junction ≥ 0.95; CER ≤ 0.08 for Latin script).
- **Against the English model:** recognition goes from unusable on French (CER 0.51) to 0.053, and junction error drops 5.6×. The English model still passes most junctions, because a 0.3 s silence is easy to place even with poor recognition.
- **Against MMS_FA:** similar pass rate, 3.7× lower mean junction error.
- **The 5 failed pairs are mostly data errors**, not alignment errors. In 4 of them one clip's transcript does not match its audio (greedy CER 0.39–0.84 on that clip, against 0.05 overall). For example, the transcript ends with LibriVox's "cet enregistrement fait partie du domaine public" but the audio does not contain it, so the aligner has to place words that are not there. Every aligner meets the same clips: MMS_FA fails 4 pairs, the English model 5.
- **Tests:** `tests/test_model_long.py` and `tests/test_model_windows.py` pass on `models/french` (7 passed).
- **Not measured:** word boundary error (no reference timings for French) and speed, which is the same as `latin_fixed` because the graph is identical.

## Missed targets (Tasks 9 and 12)

| task | target | measured |
|---|---|---|
| 9 | skipped utterances ≤ 50 (`latin_test.json`, `n_skipped`) | **71**. All 71 are rows whose MFA reference contains `<unk>`. None is an alignment failure, and the wav2vec2 yardstick skipped the same 71. |

Every other Task 9 and Task 12 target was met.
- **Task 9:** word boundary error ratio to the yardstick 0.872 (target ≤ 1.25), quantised ratio 1.000 (≤ 1.10), junction pass rate 1.00 (≥ 0.95), CER 0.028 (≤ 0.08).
- **Task 12:** junction pass rate 0.995 in both precisions (≥ 0.95), CER 0.027 in both precisions (≤ 0.15).

Not a target, but a deviation: in Task 12 Step 1, `tests/test_model.py` against the Cyrillic model gave 2 passed and 2 failed, where the plan expected 4 passed.
- **Cause:** the test text is English. With the Cyrillic model, a run of English words shares one wildcard span, which is the designed behaviour.
- **Handling:** you chose to record it and continue. No test was changed.

## Mixed script (Task 12b, `reports/mixed.json`)

| key | value | target |
|---|---|---|
| n_items | 200 | |
| n_skipped | 0 | |
| wbe_ms_second_pass | 1752.15 | ≤ 71.4 (1.5 × 47.60): **missed** |
| wbe_ms_letter_split | 1752.20 | second pass ≤ half of this: **missed** |
| run_boundary_ms | 2603.36 | |

The failure is in the first pass, not the second.
- **Wildcard too short:** the Cyrillic model gives a run of English words only a few frames of wildcard. In the traced item it got 0.18 s of roughly 10.5 s of English speech. The rest goes to blank frames and to the neighbouring Ukrainian words.
- **Second pass never runs:** spans under 0.2 s fall back to splitting by letter count, so the Latin model never sees the English audio. That is why both numbers are equal.
- **Where the weakness is:** in the starter code's wildcard scoring (`add_star_scores`). Per rule 7, it was recorded and not tuned.

## Task 13 verdict: keep standard CTC

| | standard CTC | priors 0.3 | rule |
|---|---|---|---|
| wbe_ms (test_clean) | 47.60 | 54.25 | priors must be ≤ 0.95 × standard (45.22): **no** (ratio 1.140) |
| junction pass_rate | 1.000 | 1.000 | priors must be ≥ standard − 0.01: yes |

The priors model was trained after the CTC gradient fix (see Caveats). The standard model was trained before it, so this comparison mixes two changes.

**Fair comparison, now that `latin_fixed` exists:** both models trained with the fix, standard CTC 46.47 ms against priors 54.25 ms, a ratio of 1.167. The verdict stands, and more firmly: keep standard CTC.

## Comparison with MMS_FA

MMS_FA is the torchaudio forced-alignment model from Pratap et al. (2023). It has 315M parameters, was trained on more than 1,000 languages, and its weights are CC-BY-NC 4.0. It was used here for evaluation only and is not part of zipfa.
- **Setup:** text is romanised with uroman, MMS_FA's own front end. MMS_FA's log-probs go through zipfa's own `forced_align`, so only the acoustic model differs.
- **Same evaluations:** the same utterances, pairs and mixed items as zipfa.
- **Time offset:** calibrated on dev_clean, giving −0.01 s.
- **Tool:** `tools/eval_mms.py`. Accuracy was measured on the GPU and speed on the CPU with one thread.

| measure | zipfa | MMS_FA | |
|---|---|---|---|
| parameters | 9.7M | 315.5M | 32× fewer |
| size on disk | 19.4 MB quantised / 47.0 MB full-precision | 1,262 MB | 65× smaller (quantised) |
| English word boundary error, test_clean | 46.47 ms with `latin_fixed` (68.8% within 50 ms); 47.60 ms with `latin` | **43.94 ms** (70.7% within 50 ms) | MMS_FA 5% better than `latin_fixed`; wav2vec2-base 54.58 ms |
| English junction pass rate | 1.000 | 1.000 | tie |
| Ukrainian junction pass rate / mean error | 0.995 / 4.18 ms | 0.995 / 3.23 ms | tie |
| English words inside Ukrainian, word boundary error | 1,752 ms | **42.87 ms** | MMS_FA far better |
| English words inside Ukrainian, run boundary error | 2,603 ms | **89.12 ms** | |
| CPU, one thread, 4.6 s English clip | **37 ms** quantised / 47 ms full-precision | 1,337 ms | zipfa 36× faster |
| CPU, one thread, 3.0 s Ukrainian clip | **24 ms** quantised / 31 ms full-precision | 900 ms | zipfa 37× faster |
| licence of the weights | trained on LibriSpeech (CC BY 4.0) and Common Voice (CC0) | CC-BY-NC 4.0 | zipfa can be used commercially |

What the comparison shows:
- **Single-language accuracy:** zipfa (`latin_fixed`) is within 5% of MMS_FA on English word boundaries and ties it on the Ukrainian junction test.
- **Cost:** zipfa does this at 1/32 of the parameters and runs about 36 times faster on one CPU thread.
- **Mixed-script text:** MMS_FA wins clearly. Its single romanised alphabet covers English and Ukrainian alike, while zipfa's wildcard first pass loses the English speech, as described above.

## Caveats

1. **CTC gradient bug.**
   - **The bug:** torch 2.15 with cuDNN 9.26 sends `F.ctc_loss` to cuDNN when the targets are int32 on the CPU and every target in the batch is 256 tokens or shorter. cuDNN then returns the right loss but a gradient about 30× too large, which also leaks onto padded frames.
   - **Effect:** every Ukrainian training attempt diverged until this was found.
   - **Fix:** `tools/patch_icefall.py` casts the targets to int64, and `tests/test_ctc_cudnn.py` guards the fix.
   - **Affected model:** `models/latin` was trained before the fix, so its short-target batches got wrong gradients. It was retrained with the fix as `models/latin_fixed`, which is 2.4% better on word boundaries (see above).
2. **Priors scale value.** The Task 13 check line printed a prior scale of 0.2999990 instead of 0.3. Averaging the checkpoint across epochs 20–30 turns the stored 0.30000001 into that value.
3. **Test counts.** The suite has 43 tests, 7 more than the plan's 36: 1 from Task 7 and 6 from Task 11.
   - **With both model folders set:** 41 pass and 2 fail. The 2 failures are the Task 12 English-text deviation.
   - **With no model folders set:** 37 pass and the rest are skipped.

4. **Long audio (fixed 2026-11-20).**
   - **The bug:** the first exports crashed inside onnxruntime (a Reshape error) on any audio longer than 40.08 s, though `align()` accepts up to 120 s.
   - **Cause:** icefall scripts Zipformer's relative position tables during ONNX export, which freezes them at their initial 2,000 frames.
   - **Fix:** `tools/patch_icefall.py` runs the encoder once on 121 s of input before that step, and all three models were re-exported.
   - **Effect:** outputs on the evaluation clips are bit-identical, so every accuracy number above is unchanged. Each model file grows by 2.3 MB, and the sizes in the tables are the new ones.
   - **Guard:** `tests/test_model_long.py` checks 119.5 s of audio in fp32 and int8.

## Where things are

- **Models:**
  - `models/latin_fixed/` (English, recommended), `models/cyrillic/`, plus `models/latin/` (before the fix) and `models/latin_priors/` for reference.
  - Each holds `model.onnx`, `model.int8.onnx`, `bpe.model`, `tokens.txt` and `zipfa.json`.
  - The `models/` folder is git-ignored.
- **Reports:**
  - `reports/*.json` (git-ignored) and this file.
- **Memory:** long audio is encoded in 30 s windows (`reports/memory_opt.md`): about 600 MB peak at 120 s instead of 4.3 GB, with the same accuracy.
- **Usage:**
  - `python -m zipfa.cli --model-dir models/cyrillic --audio a.wav --text "..." [--int8] [--second-model-dir models/latin_fixed] [--window-seconds 30] [--no-memory-arena]`
