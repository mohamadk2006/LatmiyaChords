# Evaluation on the test reciters: model (gru) + major/minor balance

29 tracks from 6 reciters never seen in training; 13297 beats with a trusted major/minor label.
Labels are automatic (from the separated pads), so every number is agreement with those labels.
Sections 2-5 describe the first method in the table. Its major/minor offset (0.75) was chosen on the validation reciters.

## 1. Accuracy against baselines (same beats)

| Method | Exact chord | Root |
|---|---|---|
| model (gru) + major/minor balance | 45.1% | 46.8% |
| model (gru) | 44.6% | 46.1% |
| local melody note, minor | 21.3% | 32.6% |
| vocal tonic, minor | 23.3% | 33.0% |
| track majority (uses answers) | 46.1% | 47.6% |
| same model trained on old labels (v1) | 45.2% | 46.9% |

Top-3 accuracy of the model: 74.1%

## 2. Confusion, independent of key

Where the predicted root sits relative to the labelled root (rows sum to 100%):

| Predicted root | Share of beats |
|---|---|
| same root | 46.8% |
| +2 | 8.7% |
| +4 (major 3rd up) | 8.6% |
| +3 (minor 3rd up) | 7.0% |
| +7 (5th up) | 6.0% |
| +11 | 5.3% |
| +5 (4th up) | 5.2% |
| +9 (minor 3rd down) | 3.8% |
| +8 (major 3rd down) | 3.8% |
| +10 | 3.0% |
| +1 | 1.2% |
| +6 | 0.7% |

Major/minor confusion (all beats):

| | Predicted major | Predicted minor |
|---|---|---|
| Labelled major | 50.2% | 49.8% |
| Labelled minor | 28.1% | 71.9% |

## 3. Per-class precision and recall (24 chord classes)

| Chord | Labelled beats | Precision | Recall | F1 |
|---|---|---|---|---|
| C#m | 1408 | 50% | 60% | 0.54 |
| Gm | 1218 | 69% | 74% | 0.71 |
| D | 1055 | 30% | 30% | 0.30 |
| Bm | 1002 | 39% | 49% | 0.43 |
| Cm | 876 | 65% | 59% | 0.62 |
| A | 723 | 30% | 14% | 0.19 |
| Ab | 707 | 35% | 15% | 0.21 |
| Abm | 623 | 60% | 62% | 0.61 |
| Dm | 594 | 65% | 74% | 0.70 |
| Em | 512 | 51% | 74% | 0.60 |
| F#m | 498 | 20% | 23% | 0.21 |
| G | 497 | 54% | 10% | 0.16 |
| C | 476 | 45% | 25% | 0.32 |
| Ebm | 462 | 69% | 22% | 0.33 |
| B | 446 | 34% | 56% | 0.43 |
| E | 442 | 24% | 42% | 0.30 |
| F | 429 | 55% | 52% | 0.54 |
| Eb | 368 | 26% | 32% | 0.29 |
| Am | 340 | 44% | 36% | 0.40 |
| Bb | 264 | 29% | 35% | 0.32 |
| C# | 159 | 58% | 38% | 0.46 |
| Fm | 127 | 50% | 39% | 0.44 |
| Bbm | 63 | 21% | 30% | 0.25 |
| F# | 8 | 5% | 62% | 0.09 |

Macro average (every class counts equally): precision 42.8%, recall 42.3%, F1 0.39
Micro average (every beat counts equally): 45.1% (equals accuracy for single-label classification)

## 4. Is the model really better than the baselines? (McNemar test)

H0: the two methods are equally accurate. b = model right, baseline wrong; c = model wrong, baseline right.

| Baseline | b | c | chi-square | p-value | Tracks where model wins / loses |
|---|---|---|---|---|---|
| model (gru) | 933 | 862 | 2.7 | 0.098 | 15 / 14 |
| local melody note, minor | 3873 | 704 | 2192.8 | < 0.001 | 28 / 1 |
| vocal tonic, minor | 3887 | 986 | 1725.8 | < 0.001 | 23 / 6 |
| track majority (uses answers) | 2134 | 2267 | 4.0 | 0.047 | 15 / 14 |
| same model trained on old labels (v1) | 1193 | 1203 | 0.0 | 0.854 | 16 / 13 |

Caution: McNemar assumes independent samples. Neighbouring beats of one track are not independent,
so the p-values are optimistic. The last column (per-track wins and losses) is the safer evidence.

## 5. By reciter

| Reciter | Tracks | Exact chord |
|---|---|---|
| Khudair Abbas | 7 | 46.2% |
| Murtadha Harb | 2 | 68.2% |
| Muslim Al-Waeli | 7 | 47.9% |
| Qahtan Al-Budairi | 8 | 43.1% |
| Sayyed Salam Al-Husseini | 4 | 31.5% |
| own production | 1 | 47.6% |
