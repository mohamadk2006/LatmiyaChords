# Overnight results (24 Nov, 01:40–04:00)

## The headline

**The model is better: 50.4% exact chord on the 6 unseen test reciters, up from 45.4%.**
- **Top-3:** 80.6%, up from 77.4%.
- **Root:** 52%, up from 46%.
- **Significance:** better on 21 of 29 test songs and 5 of 6 reciters (McNemar p < 10⁻³⁶).
- **The change:** the same GRU trained with a *noise-robust loss* (GCE), as 3 models averaged.
- **Plugin:** now uses it automatically. The full plugin test passes.

It was chosen on the 2 validation reciters, and the test set was scored once.

**Caveat:** the gain was smaller on validation (+0.7 points) than on test (+5). Top-3 was even 2.7 points *lower* on validation. Expect a real improvement, but treat "+5" as the optimistic end.

---

## What I tested (everything you approved)

| # | Idea | Result (validation unless stated) |
|---|---|---|
| 1 | **Capacity test** (4× bigger GRU, no dropout) | Training accuracy reached **96.6%** while validation fell to 37%. The model *can* memorise; size is **not** the limit |
| 2 | Chord-function head (tonic / subdominant / dominant) | 46.2% vs 46.0%: within noise |
| 3 | Class reweighting | 45.4%: worse |
| 4a | Pitch blur (intonation drift) | 46.2%: within noise |
| 4b | 12 semitone bins instead of 24 quarter tones | **44.8%: worse**. Quarter tones carry information |
| 5 | **Noise-robust loss (GCE)** | **Winner.** Best exact *and* macro F1 at every major/minor setting |
| 6 | Standard metrics (mir_eval etc.) | Done, see below |
| 7 | Active learning ("which bars to check first") | Most-uncertain-first wins; **added to the plugin** |
| 8 | **Multi-labeller vote** (Chordino, BTC, madmom) | Chordino labels chords better than ours, but retraining on its labels **did not help** |
| 9 | Hooktheory pretraining | **Not done**: the dataset needs a login at all three sources |
| 10 | GCE + function / + blur / other GCE strengths / GCE on the new labels | None beat plain GCE (46.9% consensus) |

## The multi-labeller test (your question)

On the synthetic benchmark (12 songs with known chords), scored on major/minor:

| Labeller | Dev half | Test half |
|---|---|---|
| **Chordino** | **83.2%** | **78.5%** |
| BTC | 74.5% | 69.9% |
| Ours | 65.3% | 65.9% |
| madmom | 66.0% | 61.4% |
| Vote: ours + BTC + Chordino | 82.2% | 76.9% |

- **Where Chordino and BTC agree:** their label is right **94–97%** of the time, on about 70% of beats.
- **On the 145 real songs:** this gives trusted labels on **78% of beats**, versus 42% for our old labels.
- **Our old *confident* labels:** agree with Chordino 94% of the time. That is why the old training data was already fairly clean, only smaller.
- **Retraining on the new labels:** **no gain** (44.5% vs 43.9% on the agreement yardstick). More clean labels did not help, matching the learning curve and the capacity test.
- **Takeaway:** the limit is how much a melody alone says about the chord, not the labels or the model size.

## Standard metrics (test, the plugin's full pipeline)

| Metric | Old model | New model |
|---|---|---|
| mir_eval majmin (time-weighted) | 44.7% | **49.9%** |
| mir_eval root | 46.5% | **52.4%** |
| Chord function (T/S/D) | 55.6% | **60.8%** |
| Note-in-chord (labels: 55.3%) | 54.9% | **55.9%** |

**Note-in-chord** is the share of sung notes inside the chosen chord. The new model's chords fit the melody as well as the labelled chords do. For comparison, the published melody-only harmonizers score 35–47% exact (from clean notes, not a voice).

## Plugin changes (built and tested offline, not yet in Cubase)

1. **New model.** The helper loads `models/gce_s0-2.pt`. Delete those 3 files to go back to the old model.
2. **"check" tag** on the 3 unlocked bars the model is least sure about.
   - In simulation, checking these first gives **59.0%** of bars right after 20 checks, versus 56.8% going left to right (test reciters).
   - After you lock one, the tag moves to the next most uncertain bar.
3. **Test fix.** The offline test failed when bar 1 is not at 0 s. The cause was MIDI tick rounding in the *test*; the plugin's output was correct.

The progression weight stays at 0.25 so the "chord changes" slider still works. This costs 0.1 point on validation.

## Not done / unverified

- **Listening test:** needs your ears. The project's past decisions were made by ear, so please compare the old and new chords on a song you know.
- **Hooktheory pretraining:** dataset not downloadable without an account.
- **madmom:** runs at about 2× real time, too slow for 39 hours of audio, so it was used on the synthetic benchmark only.

## Where everything is

- **Results:** `outputs/night_results.json`, `night_final_val.json`, `night_final_test.json`, `night_test_diagnostic.json`, `ext_labellers_synth.json`, `metrics_std_*.json`, `active_sim_*.json`.
- **Scripts:** `src/night.py`, `night_final.py`, `ext_eval.py`, `labels_v3.py`, `metrics_std.py`, `active_sim.py`, `ext/run_ext.py`.
- **New label sets:** `data/labels_v3`, `data/labels_consensus`, `data/ext_labels`.
- **Findings log:** appended to `README.md` and `plugin/README.md`.
