# Legacy tools (do not use for any claim)

This folder holds the AGD 2.x benchmark and report scripts in `legacy/tools/`. They are kept
for history and so that the audit findings can be traced. **The numbers they produced are
invalid and must not be cited.** See section 3.2 (and 3.3) of
[the audit](../docs/reports/AGD_Audit_and_General_Detector_Concept.md).

Why the results are invalid:

- **Silent synthetic fallback.** The dataset loaders wrap the download in a bare `except:` and
  pad the dataset with placeholder text or random-noise images when it fails. The committed
  results contain only `synthetic-*` rows, not HC3 or CIFAKE data.
- **Threshold tuning on the test set.** `build_final_report.py` tries thresholds and score
  directions on the test set until the F1 passes a bar, which inflates any reported number.
- **Random accuracies.** The former `benchmark.py` generated accuracy with
  `random.uniform(...)` and printed a success message. It has been deleted.
- **Mislabelled media samples.** `media_benchmark.py` labelled a piano recording as TTS, a
  channel-test file as a human microphone, and a rendered globe GIF (plus injected noise) as
  camera footage and deepfake video, with n = 2 per modality.

The scripts also point to the old repository layout (for example `tools/...` paths and
`modules/` imports) and will not run unmodified from here.

For measurement, use the AGD 3.0 evaluation harness instead: `python -m agd.eval calibrate`
and `python -m agd.eval run`. It refuses to run on missing data and guards against leakage
between the calibration and test sets.
