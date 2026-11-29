# Qualitative audio error audit – MobileNetV3-Small (best model)

Method: of the 30 test errors made by MobileNetV3-Small (758 test clips), we selected 10: the 6 most confident
and the 4 least confident errors (`error_audit_candidates.csv`). We listened to each clip (the centre 4 s for long
clips, since that is all the model sees) and checked whether the dataset label matches what we hear.
Only these 10 of the 30 errors were audited.

| # | sample_id | file | true label | model prediction | confidence | length (s) | What we heard | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | 106 | Birds-0040 | Birds | Crows seagulls and magpies | 1.000 | 3.8 | Bird sound, matches the label | Model error, label correct |
| 2 | 100 | Birds-0034 | Birds | Cicadas and crickets | 0.994 | 5.0 | Bird sound, matches the label | Model error, label correct |
| 3 | 5045 | saw-0040 | Workshop | Vacuum cleaner fan and hairdryer | 0.990 | 5.0 | Saw, matches the label | Model error, label correct |
| 4 | 2732 | motorbike pass-by-0010 | Vehicle pass-by | Vehicle idling | 0.984 | 4.0 | Motorbike passing by, matches the label | Model error, label correct |
| 5 | 2738 | motorbike pass-by-0016 | Vehicle pass-by | Vehicle idling | 0.984 | 4.0 | Motorbike passing by, matches the label | Model error, label correct |
| 6 | 2610 | motorbike idling-0029 | Vehicle idling | Lawn mower brush cutter and olive shaker | 0.980 | 33.8 | Motorbike idling, matches the label | Model error, label correct |
| 7 | 2593 | motorbike idling-0012 | Vehicle idling | Lawn mower brush cutter and olive shaker | 0.403 | 12.0 | Motorbike idling, matches the label | Model error, label correct |
| 8 | 2426 | fan-0021 | Vacuum cleaner fan and hairdryer | Thunder fireworks and gunshot | 0.408 | 31.2 | Fan, matches the label | Model error, label correct |
| 9 | 1999 | Alarms-0001 | Sirens and alarms | Workshop | 0.427 | 29.7 | Alarm, matches the label | Model error, label correct |
| 10 | 2768 | motorbike pass-by-0046 | Vehicle pass-by | Lawn mower brush cutter and olive shaker | 0.457 | 49.6 | Motorbike passing by, matches the label | Model error, label correct |

## Summary

- **Label errors: 0 of 10.** In every audited clip the dataset label matches what we hear, so these are genuine
  model errors, not noisy labels.
- **Confident errors (1–6, confidence ≥ 0.98) all involve acoustically related classes:** bird vs crow/cicada,
  saw vs fan, motorbike pass-by vs motorbike idling, motorbike idling vs lawn mower. The model is very sure
  and wrong, so the confidence score alone cannot be used to flag these cases.
- **Motorbike clips account for 5 of the 10 audited errors** (4, 5 and 10 are pass-by clips predicted as
  idling or lawn mower; 6 and 7 are idling clips predicted as lawn mower).
- **Not determined by listening:** why the model makes these mistakes. Possible causes (several sound sources,
  steady broadband engine noise that looks similar in log-Mel, event outside the centre 4 s of the long clips) are
  hypotheses; we did not test them. Clips 6, 8, 9, 10 are 30–50 s long, so the model saw only a small part of them.
- **Scope:** 10 of 30 errors, one seed, so this does not describe all errors.
