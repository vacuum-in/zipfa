# zipfa starter kit

Tested starting files for the "Implementation plan" tab of the doc
"Splitting forced-alignment models by script: Latin and Cyrillic".

| File | What it is |
|---|---|
| `tools/patch_icefall.py` | Applies the icefall changes (20 ms output, label priors, data paths, encoder initialisation). Written against icefall commit `d7c83d52be10fc96931ef8527e636e9cb57f0d19`. |
| `icefall_extra/ctc_priors.py` | Label priors module copied into icefall by the patch script. |
| `tools/make_lang.py` | Builds the fixed character tokenizer of a script. |
| `zipfa/text.py` | Alphabets, word normalisation, script detection. |
| `zipfa/align.py` | CTC Viterbi alignment, wildcard scores, word timings. |
| `zipfa/aligner.py` | Text + frame scores -> word timings; consecutive out-of-script words share one wildcard. |
| `zipfa/mixed.py` | Second pass: re-align wildcard runs with the other script's model. |
| `zipfa/features.py` | 80-dim filterbank features with kaldi-native-fbank. |
| `tests/` | 25 tests for the files above. Run `python -m pytest -q`. |

Everything else (data preparation, model loading, command line, evaluation) is
written by following the plan.
