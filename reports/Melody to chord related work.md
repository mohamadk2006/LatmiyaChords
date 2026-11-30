# Latmiya chords stand nearly alone in research

**Bottom line.** In our search we found **no other system that suggests chords from a sung Arabic (quarter-tone) vocal**. We also found no system of any kind that reports a measured chord accuracy from sung audio on singers it has never heard. The closest relative is Microsoft's MySong (2008). It uses almost the same recipe as ours (a pitch histogram per bar, a chord HMM, Viterbi, and sharing across the 12 keys), but it was judged only by listeners, with no accuracy number ([MSR](https://www.microsoft.com/en-us/research/?p=145410); [AAAI 2008](https://microsoft.com/en-us/research/uploads/prod/2016/02/mysongaaai2008.pdf)). The academic harmonizers nearest to our task work from clean symbolic melodies of Western songs. They report **35-38% exact accuracy over 49 chord classes** ([Yeh et al. 2021](https://ar5iv.labs.arxiv.org/html/2001.02360)) and about **47% for a 1-bar model over 24 triads** ([Lim et al. 2017](https://arxiv.org/pdf/1712.01011)). Our **44% exact / 58% acceptable / 77% top-3** (cross-validation over 41 reciters and 759 songs, each song predicted by a model that never heard its reciter; project measurement) is in the same range, from noisier input. The inputs, labels and scoring are not the same, though, so this does not mean we are "as good as" those systems. Commercial tools (Cubase, Logic, Melodyne, Scaler) *transcribe* chords from audio where several notes sound together. None we found *harmonizes* a solo vocal, and none re-solves the whole progression after a user locks a chord. Our 44% is agreement with labels that are only about 82% correct, so the true accuracy is still unknown.

---

## Three families of related work, one close cousin

Related work falls into three groups. The first and largest is **symbolic melody → chord symbols**: Lim 2017, Yeh 2021, SurpriseNet, AutoHarmonizer, ReaLchords and the 2025-26 masked transformers. Nearly all of them are trained on Western lead sheets (Wikifonia, Hooktheory) ([Yeh](https://ar5iv.labs.arxiv.org/html/2001.02360); [ReaLchords](https://arxiv.org/html/2506.14723v1)). The second, very small group is **sung audio → chords**. MySong is its main member. The third is **sung audio → backing-track audio**: SingSong, FastSAG, AnyAccomp and MIDI-SAG. These output sound, not chord names, so they report audio-quality scores (FAD) or key accuracy rather than chord accuracy ([SingSong](https://ar5iv.labs.arxiv.org/html/2301.12662); [MIDI-SAG](https://arxiv.org/html/2602.22029v2)).

| System | Input | Chords | Closest to us in |
|---|---|---|---|
| MySong 2008 | Sung audio | Per bar, HMM | Whole pipeline |
| Lim 2017 | Symbolic | 24 triads | Vocabulary, bar histogram |
| MIDI-SAG 2026 | Vocal → MIDI | Chroma | Labels from separated stems |
| Masked transformers 2025-26 | Symbolic | 348 types | Locking chords at positions |

Two neighbours deserve a closer look. **MIDI-SAG** gets its training chords by running a chord detector on *separated backing tracks*. That is the same "labels from stems" idea as our Demucs pipeline, applied to Mandarin pop ([MIDI-SAG](https://arxiv.org/html/2602.22029v2)). The **encoder-only masked transformers** let users fix chords at chosen positions, similar to our lock-and-re-decode feature, and B* search does the same for autoregressive models ([PMLR v303](https://proceedings.mlr.press/v303/kaliakatsos-papakostas26a.html); [arXiv 2512.07627](https://arxiv.org/pdf/2512.07627)).

On the Arabic side, the work is about *recognizing* the mode, not *harmonizing* it. Maqam and makam recognition uses pitch-distribution templates, the same family as our 24-bin histogram. Examples are Gedik & Bozkurt for Turkish makam, and Arab-Andalusian nawba recognition, which reached **75% on 77 recordings** ([SMC 2018](https://research.unipd.it/retrieve/e14fb26b-4893-3de1-e053-1705fe0ac030/2018-pretto_SMC_final.pdf)). Quran maqam classifiers report **95.7%**, but on only **2 reciters** with random splits ([IEEE Access 2021](https://doaj.org/article/757fc24a63944092a3a44394a4679be9)). The nearest generative work is MazzikaAI, which prompts a text-to-music model for maqam accompaniment ([arXiv 2608.10360](https://arxiv.org/abs/2608.10360)), and AMICOR, a corpus that pairs vocal improvisation with instrumental responses ([GitHub](https://github.com/FadiGhawanmeh/AMICOR)). Neither outputs chord labels. We found no work on latmiya and no chord-annotated Arabic dataset ([maqam notes, ORD-CC32](https://arxiv.org/abs/2506.14503)).

## Our 44% sits between symbolic harmonizers and full-mix transcribers

The numbers below come from different tasks. Read them as a map of the field, not a leaderboard.

| System | Setting | Reported score |
|---|---|---|
| **Ours** (gcev5, 2,034 training songs) | Sung audio, 24 triads, unseen reciters (5-fold CV, 41 reciters), auto labels | **44%** exact, 58% acceptable, 77% top-3 |
| Lim 2017 (1-bar DNN) | Symbolic, 24 triads, per bar | 46.93% |
| Yeh 2021 MTHarmonizer | Symbolic, 49 classes | 38% |
| Interpretable harmonizer | Hooktheory | 20.5% exact, 31.7% root |
| BTC (ACE) | Full mix, majmin, time-weighted | 82.7% |
| Human annotators | Pop, majmin agreement | 73% |

Sources, top to bottom: project measurement; [Lim](https://arxiv.org/pdf/1712.01011); [Yeh](https://ar5iv.labs.arxiv.org/html/2001.02360); [arXiv 2610.22416](https://arxiv.org/pdf/2610.22416); [BTC](https://ar5iv.labs.arxiv.org/html/1907.02698); [Koops et al. 2019 via arXiv 2509.01588](https://arxiv.org/html/2509.01588).

**Why these are not comparable.** The symbolic harmonizers have **perfect notes** as input, while ours come from pYIN tracking of a real voice. Their labels are **human** (Hooktheory, Wikifonia); ours are **automatic and about 82% correct** (project measurement). Their test songs come from the same distribution as training; our test reciters are **unseen**. Yeh uses **49 classes** at bar or half-bar level, while we use **24 classes per beat**. Full-mix chord transcription (ACE) **hears the chords themselves**, while we hear only the melody. That explains why ACE systems sit around **80-87% majmin** ([BTC](https://ar5iv.labs.arxiv.org/html/1907.02698); [arXiv 2604.24386](https://arxiv.org/html/2604.24386)), and why even a pop-trained ACE model falls to **68% majmin on classical lieder** ([arXiv 2508.05878](https://arxiv.org/html/2508.05878v1)). ACE scores are also **weighted by duration in seconds**, whereas ours is scored per beat. The two match only if beats have equal length, and rubato in recitation breaks that ([mir_eval docs](https://mir-eval.readthedocs.io/latest/api/chord.html)).

**What the comparison does say.** Melody-only harmonization has a low ceiling even with clean data: strong models score 35-38% exact ([Yeh](https://ar5iv.labs.arxiv.org/html/2001.02360)). The authors note that "there are no strict answers" for this task. Expert humans agree on the root of pop chords only about **76%** of the time ([arXiv 2509.01588](https://arxiv.org/html/2509.01588)). Our top-3 figure fits that ambiguity. Hookpad Aria, a commercial melody→harmony tool, has users accept about **23%** of its suggestions ([arXiv 2502.08122](https://arxiv.org/abs/2502.08122v1)). That is a usage metric, not accuracy, but it shows that "right on the first try" is rare even in a shipped product.

**Honest weak spots against these baselines.** On the original 29-song test, our exact accuracy then (45%) equalled an oracle that always predicts the song's most common chord (46%). That oracle cheats by using the labels, so nobody can deploy it, but it shows that most of our exact-match score is "getting the home chord right". Root accuracy (46% in cross-validation) is barely above exact accuracy (44%). So almost all our errors are a wrong root, not just a major/minor mix-up. Results per reciter range from **9% to 87%** in cross-validation (41 reciters), and macro F1 on the original test was **0.39**, so rare chords are weak (all project measurements). Finally, Yeh, MySong and ReaLchords all ran **listening tests**, and we have not.

## Where we beat them

**The only measured accuracy from sung audio that we found.** MySong reported listener ratings only ([MSR](https://www.microsoft.com/en-us/research/?p=145410)). The vocal-to-audio systems report FAD, preference or key accuracy, such as MIDI-SAG's **0.555 key accuracy** when melody is detected from audio ([MIDI-SAG](https://arxiv.org/html/2602.22029v2)). We report exact, root, acceptable, top-3 and macro F1 on held-out singers, with 95% ranges, measured against no-learning baselines (about 18% exact / 31% acceptable) (project measurement).

**A stricter evaluation than the Arabic MIR work.** The 92-96% maqam results come from **2 reciters** or **7 dastgahs** with random splits ([IEEE Access](https://doaj.org/article/757fc24a63944092a3a44394a4679be9); [BiLGNet](https://arxiv.org/pdf/2203.15335)). Our cross-validation by reciter (41 reciters, 759 songs, every song tested by a model that never heard its reciter) is rarer in this literature and much harder.

**Quarter-tone input in a harmonizer.** We found no other harmonizer that takes quarter-tone or maqam input. Every chord detector found, in research or commercial products, assumes 12 equal semitones ([tools notes: Korg Pa5X Oriental, Ableton maqam presets](https://www.korg.com/us/products/synthesizers/pa5x_oriental/); [Ableton](https://tuning.ableton.com/arabic-maqam/maqam-guide)).

**A leakage finding the field has not reported.** A spectrogram CNN on Demucs vocals reached 76%, and our controlled test traced that to instrument bleed (project measurement). In the chord-recognition literature we read, source separation is used to *remove* vocals or isolate bass for small gains of about 1 point ([arXiv 2509.18700](https://arxiv.org/html/2509.18700v1)). We found no paper that measures bleed as a leakage path. AnyAccomp designs its model to resist separation artefacts but does not quantify leakage ([AnyAccomp](https://arxiv.org/html/2509.14052v1)). This is a reportable method contribution.

**A plugin workflow no product we found matches.** Cubase can create chords from audio only when it has "three or four different note pitches playing simultaneously", so a solo vocal does not qualify ([Steinberg help](https://steinberg.help/nuendo/v12/en/cubase_nuendo/topics/chord_functions/chord_functions_from_audio_events_extracting_t.html)). Cubase 15 added no melody-harmonization feature ([Steinberg press release](https://ocl-steinberg-live.steinberg.net/_storage/asset/818311/storage/master/Press%20Release%20-%202025-11-05%20-%20Cubase%2015%20-%20EN.pdf)). Melodyne, FL Studio and Hookpad Aria offer alternative chords ([Celemony](https://helpcenter.celemony.com/M5/doc/melodyneStudio5/en/M5tour_ChordTrackAndDetection); [Image-Line](https://www.image-line.com/fl-studio-learning/fl-studio-online-manual/html/pianoroll_chordprogression.htm); [Hooktheory](https://www.hooktheory.com/blog/generative-ai-songwriting/)). None we found re-solves the *rest* of the song after the user locks one chord. Scaler's audio detection gives chords "with no sync timings" ([Scaler forum](https://forum.scalermusic.com/t/no-detection-from-audio/16166)). Our plugin snaps to Cubase's bar grid. One caveat: "none found" covers only the tools we checked, and no vendor publishes accuracy numbers to compare with.

**What we share rather than lead.** Mining labels from separated stems is also done by MIDI-SAG ([MIDI-SAG](https://arxiv.org/html/2602.22029v2)). Sharing across transpositions dates back to MySong ([AAAI 2008](https://microsoft.com/en-us/research/uploads/prod/2016/02/mysongaaai2008.pdf)). Locking chords at positions exists in research transformers ([PMLR v303](https://proceedings.mlr.press/v303/kaliakatsos-papakostas26a.html)). What is new is the combination, plus the genre.

## The true accuracy is unknown, and that matters most

Our 44% measures **agreement with labels that are about 82% correct**. If model errors and label errors were independent, true accuracy would be about 44 / 0.82 ≈ 54% ([improvement notes, derived from the pseudo-labelling literature](https://arxiv.org/abs/2602.19778)). **Treat this as a rough, unverified inference, not a result.** The errors are probably *not* independent. The labeller and the model likely trip on the same ambiguous bars, such as relative major/minor or fifth-related chords. Correlated errors could push true accuracy either above or below 54%.

Beats within a song are correlated, so the error bar depends on the number of songs, not beats. Assuming a spread of 0.10 between songs, the 95% error bar is about **±6 points with 10 songs and ±4.4 with 20** (own calculation in the notes, using the standard 1.96·SD/√k formula). For a listening test that is why we recommend about 15-20 songs across several reciters. (For the label-agreement score itself, cross-validation over 759 songs already gives about ±1.6 points.)

## Status update (30 Nov)

Since this report was written (26 Nov), the headline numbers moved from a fixed 29-song test to **5-fold
cross-validation by reciter** (759 songs, 41 reciters). That showed the old 45-53% test figures were optimistic
(the 6 test reciters are easier than average). It also showed that **more data helps** (+2.8 points exact going
from ~570 to ~1,550 training songs per fold), so the plugin now uses the model trained on 2,034 songs (gcev5).

| # | Idea from the list below | Status |
|---|---|---|
| 1 | Standard metrics | Partly done: root, near, acceptable, top-k, note-in-label (62%), bootstrap ranges; mir_eval and listening test not yet |
| 2 | Capacity test | Done: wider GRUs on 992 and 2,034 songs gave no gain |
| 3 | Labeller vote | Not done |
| 4 | Chord-function head | Not done |
| 5 | Hooktheory pretraining | Not done |
| 6 | Class reweighting | Not done |
| 7 | Pitch augmentation / bins | Sub-beat and held-note inputs tried, no gain; jitter not done |
| 8 | Noise-robust loss (GCE) | Done: it is the current model |
| 9 | Labels from plugin locks | Not done (product work) |

## Prioritized improvements

**Already tried with no gain** (project measurement): bar-position inputs, bar-mean histogram, soft labels, 5-model ensemble, pitch-roll CNN, whole-song key input, and a song-level chord prior from user locks. More data helps slowly: 25% of the songs gave 42.7-43.9%, versus 45.5-46.5% with all of them. Training accuracy is only 47-54%, so the model **underfits**. That one fact shapes the whole list below.

| # | Idea | Expected gain · cost | Evidence |
|---|---|---|---|
| 1 | Report standard metrics | No accuracy change; makes results citable; hours | mir_eval, Yeh, ReaLchords |
| 2 | Capacity test: train a larger model until train acc > 80% | Diagnosis; hours | Underfitting |
| 3 | Labeller vote (ours + BTC + Chordino on stems) | Raises label ceiling; 1-2 weeks | Pseudo-labelling ACE |
| 4 | Chord-function auxiliary head | +~3 pts (symbolic); a day | MTHarmonizer |
| 5 | Pretrain on Hooktheory histograms | A few pts at most; ~1 week | Learning curve, HTPD3 |
| 6 | Class reweighting | Better macro F1, slightly lower exact; hours | ChordFormer |
| 7 | Pitch augmentation, finer bins | Unknown; a day | Makam histograms |
| 8 | Noise-robust losses (GCE, co-teaching) | 0 to +3 pts; a day | FSDnoisy18k |
| 9 | Active learning from plugin locks | Clean labels over time; product work | GLC |

**1. Report standard metrics.** Use `mir_eval` to report duration-weighted root and majmin plus segmentation (`seg`). Also report Yeh's **chord-function accuracy** (3 classes; MTHarmonizer reached 69%) and ReaLchords' **note-in-chord %**, the share of melody notes that belong to the chord (human-written chords score 70.94%) ([mir_eval](https://mir-eval.readthedocs.io/latest/api/chord.html); [Yeh](https://ar5iv.labs.arxiv.org/html/2001.02360); [ReaLchords](https://arxiv.org/html/2506.14723v1)). This makes our numbers sit directly beside published ones. A small blind listening test (original song vs. model vs. labeller) would match what Yeh and MySong did.

**2. Run the capacity test before any noise trick.** Noise-robust methods help when a model *memorizes* wrong labels ([Song et al. survey](https://arxiv.org/abs/2007.08199)). Ours cannot even fit them. If a much larger model still cannot pass about 80% training accuracy, then one histogram per beat does not carry enough information. In that case, more context (melody across bars) matters more than any change to the labels.

**3. Build a better labeller by voting.** A student trained on teacher labels reaches **97-99%** of the teacher. Adding true labels lets it beat the teacher (majmin **80.24 vs 78.98**) ([Phan et al. 2026](https://arxiv.org/html/2602.19778v3)). Running two or three labellers on the instrumental stem and keeping only the beats where they agree raises our ceiling, and it gives a free confidence score for each beat. Caveat: BTC and Chordino were trained on Western pop, so check them on a few songs by ear first. Also keep the vocal out of the teacher's input, to avoid leaking the target.

**4. Add a chord-function head.** Predicting tonic/subdominant/dominant as a second task raised exact accuracy from **35% to 38%** and function accuracy from 65% to 69% on symbolic data ([Yeh](https://ar5iv.labs.arxiv.org/html/2001.02360)). It is cheap and fits the equivariant GRU, since function is relative to the key. It is also distinct from the whole-song key input we already tried.

**5. Pretrain on Hooktheory mapped to 24-bin histograms.** Hooktheory has **9,226-15,440** clean melody/chord pairs ([Yeh](https://ar5iv.labs.arxiv.org/html/2001.02360); [arXiv 2601.16150](https://arxiv.org/html/2601.16150v1)). Our learning curve shows only about 2-3 points for 4× more data (project measurement), and Western harmony differs from latmiya practice. Expect a few points at most. Fine-tune with a small learning rate.

**6. Reweight classes if rare chords matter.** ChordFormer's reweighted loss raised average per-class accuracy from **38.8% to about 44.7%**, at a small cost in frame accuracy ([ChordFormer](https://arxiv.org/html/2502.11840v1)). This targets our 0.39 macro F1, not the headline 44%.

**7. Augment pitch and test bin choices.** Turkish makam work uses much finer bins than 24 per octave, because real intonation drifts from 24-TET ([ISMIR 2013](https://archives.ismir.net/ismir2013/paper/000185.pdf)). Practitioners avoid putting half-flat degrees into chords and treat them as non-chord tones ([DergiPark 2025](https://dergipark.org.tr/tr/download/article-file/4380418)). Worth testing: pitch jitter of ±½ bin, soft assignment of each note to nearby bins, and merging quarter-tone bins into their neighbours. The gain is unknown.

**8. Noise-robust losses only after #2 shows memorization.** On noisy audio labels, the GCE (Lq) loss gave **+2.7 points** and soft bootstrapping +1.5 ([Fonseca et al.](https://ar5iv.labs.arxiv.org/html/1901.01189)). Our soft-label attempt already failed, which fits the underfitting diagnosis.

**9. Use the plugin to collect clean labels.** Every bar a user locks is a trusted label. Ask users about the bars with the highest uncertainty, and track "corrections needed to reach X%" as an interaction metric. We found no published numbers for this in music, so treat it as a product bet, not a proven accuracy gain.

## Conclusion

The literature reframes our result. Our 44% looks low next to the 80%+ of chord transcription, but that compares two different tasks. The honest comparison is with melody-only harmonizers, which sit at 35-47% even with perfect notes and human labels, and with human annotators, who disagree on about a quarter of roots. Against that background, our real gap is not the model. It is that **we cannot yet say how accurate we are**, because we have no listening test and our labels are only about 82% correct. The cheapest, highest-value work is therefore measurement: compute standard metrics and run a listening test.

On the modelling side, the underfitting plus seven failed tweaks point to one limit: a melody heard beat by beat underdetermines its chords. Gains are likelier from better labels (labeller voting), musically structured targets (chord function) and the plugin's human-in-the-loop locks than from more architecture. The novelty claims that survive our search are a quarter-tone, speaker-independent harmonizer for an unstudied genre; a documented separation-bleed leakage trap; and a DAW workflow that re-solves the whole progression around user locks. Each of these holds as "none found in our search", not as proof that nothing exists. A targeted search of the CompMusic and ISMIR late-breaking proceedings would firm them up.
