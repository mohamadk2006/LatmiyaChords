# Model comparison (25 Nov)

All models use the same songs, the same reciter split (train 10 reciters, validation 2, test 6 unseen)
and the same automatic labels. Score: exact chord (24 major/minor) on confident beats. Models were
chosen on validation; test was scored once at the end.

| Model | Validation | Test |
|---|---|---|
| **GRU, noise-robust loss (GCE), 3 seeds: current plugin model** | **47.1%** | **50.4%** |
| Transformer over beats, same loss, 3 seeds | 46.1% | 47.5% |
| MLP, no sequence (beat + local + song histograms) | 43.8% | 41.2% |
| Logistic regression, equivariant form | 43.0% | 41.2% |
| Logistic regression, 24 classes + transposition augmentation | 42.5% | 39.5% |
| MERT embeddings of the vocal + GRU, 3 seeds | 34.6% | 34.6% |
| Gradient-boosted trees, equivariant form | 29.7% | 29.8% |
| Gradient-boosted trees, 24 classes | 27.3% | 25.4% |
| GRU + MERT averaged (MERT weight 0.25) | 45.9% (worse than GRU alone) | 50.5% |
| Simple baselines (for reference) | | about 22% |

## What each result means

- **The GRU stays the best model.**
  - **The Transformer** sees the same inputs and comes close, but loses on test: worse on 20 of 29 songs (McNemar p ≈ 10⁻¹³). Attention across the whole song brought nothing the GRU's memory doesn't already capture.
  - **The classical models** (logistic regression, MLP) reach 41–44%. They see each beat with a fixed window of context. The GRU's +6 to +9 points on test come from reading the melody as a sequence.
  - **Gradient-boosted trees** do poorly (25–30%). They aren't tuned, and I haven't investigated the cause.
- **Writing every model in "equivariant form" helps a little.** One scorer is reused for all 12 keys, which is the trick the GRU uses: logistic regression gains +1.7 points on test this way.
- **MERT, a large pretrained music model, was the one idea that changes the input.** It needed a 380 MB download.
  - **It is honest:** in the leakage test it scores 12.4% with pad bleed vs 12.3% without, while the earlier spectrogram CNN scored 35% vs 11%.
  - **But it is much weaker (35%).** Its features have no pitch axis, so the model must learn every key separately from 102 songs. It memorises them (58–71% on its training songs).
  - **Averaging it with the GRU** made validation worse at every weight. By our rule (choose on validation) it is not used, although test was +0.1 points (p = 0.02).
  - **A fairer test** would extract MERT on pitch-shifted copies of every song (key augmentation): about 70 minutes of computing per shift, ×11 shifts.

## Conclusion for the report

Across 8 model families, the sequence model on quarter-tone pitch histograms is the best, and its
lead over models without sequence context is large and significant. A bigger or newer architecture
(Transformer, pretrained audio model) did not beat it. This matches the capacity test and the
learning curve: the limit is how much the melody says about the chord, not the model.

Scripts: `src/classical.py`, `src/night.py` (variant `tf`), `src/mert_features.py`, `src/mert_train.py`.
Results: `outputs/classical.json`, `night_final_{val,test}.json` (tag `tf`), `mert_results.json`,
`mert_bleed.json`, `mert_final_l12.json`.
