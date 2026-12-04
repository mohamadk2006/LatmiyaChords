# LatmiyaChords – chord suggestions for Arabic vocals (EECE 490, AUB)

Presented as **Maqam2Chords** (the repository keeps its first name, LatmiyaChords).

Given the vocal of a modern studio latmiya (Arabic, quarter-tone melodies), suggest matching chords and
export them as MIDI. Delivered as a VST3 plugin for Cubase: capture the vocal, analyse, review the chords
bar by bar (with two alternatives per bar), drag the MIDI onto an instrument track.

## Start here (for the graders)

**Who has the problem, and what the project lets them do.** A producer arranging a studio latmiya gets the
reciter's vocal and finds every chord by ear, bar by bar (at least twice the song's length). Maqam2Chords listens to
the vocal only and proposes one chord per bar with 2 alternatives, marks the bars to check first, and exports MIDI,
inside Cubase (VST3 plugin) or in a web page. On reciters it never heard, the right chord is among the 3 shown on
**76.3%** of beats (acceptance line 70%, met for 33 of 41 reciters), against 54.5% for the producer's own method
written as a rule.

**One command to start (any OS, about 5 minutes; Python 3.12 or newer):**
```bash
git clone https://github.com/mohamadk2006/LatmiyaChords.git && cd LatmiyaChords
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/check_results.py --demo                     # recomputes 14 headline numbers from saved results
.venv/bin/uvicorn api.app:app --port 8000                         # then open http://localhost:8000
```
(Windows: `.venv\Scripts\python` and `.venv\Scripts\uvicorn`. With Docker instead: `docker build -t maqam2chords .`
and `docker run --rm -p 8000:8000 maqam2chords`.)

| What to try | How | Expected result | Baseline |
|---|---|---|---|
| **One representative case with a known answer** | web page: **Try the example** (or `python src/demo.py demo/example_vocal.wav --bpm 90`) | 10 of 16 bars exact, the true chord among the 3 shown on 16 of 16; bars 3 and 4 (wrong) are flagged CHECK | "chord of the local melody" rule on 759 real songs: 29.4% exact, 54.5% among 3 |
| **A fresh song of your choice** | any studio latmiya MP3 in a folder: `python src/golden_set.py <folder> --out my_test.json` (Demucs separation, answer key from the band's pads and bass, the model hears the voice only) | on average 44% exact and 76% among the 3 shown; per reciter 17% to 96% | "always the home chord", printed on the same line |
| **The plugin in Cubase (macOS)** | `bash plugin/install_mac.sh`, then the steps in [Test it yourself](#test-it-yourself-rubric-10-and-11) | example vocal in Cubase: 12 of 16 bars exact | - |
| **A difficult case** | upload silence, noise, a full song (voice + band), or give a wrong tempo | refused with a one-line reason, or a full-song warning; see the reliability table | - |
| **The strongest claim, checked independently** | `python src/check_results.py --demo` (no data needed); the full rerun commands are in [rubric 13](#how-to-check-our-results-rubric-13) | "all numbers agree" | - |

### Where each rubric criterion is answered

| # | Criterion | Section | Main evidence |
|---|---|---|---|
| 1 | User and problem | [User, success and recommendation](#user-success-and-recommendation-rubric-1-2-and-12) | the producer's workflow and time per song; one real song traced (`outputs/producer_view.json`) |
| 2 | Definition of success | [same section](#user-success-and-recommendation-rubric-1-2-and-12) | right chord among the 3 shown, cost of each error type, acceptance line 70% of beats |
| 3 | Current alternative | [The current practice, as a baseline](#the-current-practice-as-a-baseline-rubric-3-and-6) | the producer's "chords that fit the melody" as a rule, same 759 songs (`src/melody_baseline.py`) |
| 4 | ML design decision | [Design decisions](#design-decisions-what-each-choice-adds-rubric-4) | one change at a time: 24 vs 12 bins, GCE loss, model size, 2,034 vs 723 songs, 36 vs 24 chords |
| 5 | Data and test validity | [Data and test validity](#data-and-test-validity-rubric-5) | split by reciter, 5-fold reciter cross-validation, the leakage test that rejected a 76% CNN |
| 6 | Measured user outcome | [Results](#results-rubric-6) and [baseline](#the-current-practice-as-a-baseline-rubric-3-and-6) | 76.3% vs 54.5% among 3 (+21.8, 95% range +19.9 to +23.3 by reciters); 33 vs 2 of 41 reciters over the line |
| 7 | Failure analysis | [When it fails, and why](#when-it-fails-and-why-rubric-7) | busy songs, a label problem (Al-Abadi), unclear pitch: cause tested, fix failed, when to work by hand |
| 8 | Approved constraint | [Distribution shift](#approved-constraint-distribution-shift-rubric-8) | never-heard reciters (cross-validation), new styles (golden set), maqam switch |
| 9 | Responsible ML | [Responsible ML](#responsible-ml-rubric-9) | fairness across reciters, robustness, human oversight, cultural fit; the main risk checked |
| 10 | Working application | [Test it yourself](#test-it-yourself-rubric-10-and-11) | Cubase plugin (ready-made build), web page + API (Docker), command line; known-answer example |
| 11 | End-to-end reliability | [Test it yourself](#test-it-yourself-rubric-10-and-11) | 16 recorded cases with expected vs observed (`outputs/reliability_tests.json`), 32 automated tests, plugin host test |
| 12 | Recommendation and depth | [User, success and recommendation](#user-success-and-recommendation-rubric-1-2-and-12) | who should use it and when not; the sus-chord decision traced from first finding to recommendation |
| 13 | Independent reproduction | [How to check our results](#how-to-check-our-results-rubric-13) | `check_results.py`, per-result commands with inputs and tolerance, contributors |

## User, success and recommendation (rubric 1, 2 and 12)

**User.** A producer arranging a studio latmiya (one of us works as one). Today the producer gets the reciter's
vocal track, plays it bar by bar and finds each chord by trying chords on a keyboard until one fits.
*Time per song by hand, from our producer: at least twice the length of the song (a 6-minute latmiya takes 12
minutes or more).*

**Constraint, agreed with our producer: one maqam per song.** The tool is meant for songs that stay in one maqam
from start to end (no switch between maqamat). Every number in this README assumes it; a song that switches
maqam is outside what we promise (see "Maqam-switch test" below).

**Decision and consequence.** For every bar: which chord to play. A wrong chord clashes with the voice and the
listener hears it; a slow search costs the producer's time.

**One real song, traced** (Ahmed Al-Saadi, "Mai Al-Thahab"; predicted by a model that never
heard this reciter; `outputs/producer_view.json`, 22 bars with labels):
- the model's first choice is right on 34 of 81 beats; the right chord is among the 3 shown on 77 of 81;
- the producer checks the 10 bars marked CHECK: 8 are wrong, and all 8 have the right chord among the 2
  alternatives (one click each);
- after those 10 checks, 50 of 81 beats are right.

**How we measure success.** Mainly: is the right chord among the 3 shown (chosen chord + 2 alternatives)? The
producer then listens to 3 options instead of searching 24. Errors do not cost the same:

| Error | Cost to the producer |
|---|---|
| wrong, but the right chord is one of the 2 alternatives | one click |
| wrong, and not among the 3 shown (23.7% of beats) | a search from scratch, as today |
| wrong and not marked CHECK | the worst: it may go unnoticed |

CHECK points to the errors: a bar marked CHECK is wrong 71% of the time, an average bar 56%.

**Acceptance condition.** The tool is worth using for a reciter if the right chord is among the 3 shown on at
least **70%** of beats: then at most about 1 bar in 3 still needs a search from scratch. A 60% line would be
passed by 38 of 41 reciters and prove little; 80% by only 13.

**Result** (reciter cross-validation, 759 songs, 41 reciters, each song predicted by a model that never heard its
reciter; `src/producer_view.py`): right chord among the 3 shown on **76.3%** of beats (73.5-78.4%, 95% range
resampling reciters): **the condition is met**. It is met for **33 of 41 reciters** (581 of 759 songs).
The current practice as a rule ("try the chords that fit the melody", below) reaches 54.5% and meets the line for
only 2 of 41 reciters.

**Recommendation.**
- Use it as a first draft for each song, and check the CHECK bars first.
- Keep working by hand for reciters where it falls short, e.g. Jalil Al-Karbalai 17% (only 3 songs),
  Hussein Al-Abadi 39%, Jaafar Al-Kashaami 57%.
- Keep working by hand when the song needs sus or power chords (the model only suggests major and minor; sus
  is not predictable from the voice, see the 36-chord result below) and when the tempo is not known.
- Keep working by hand on recordings where more than about 45% of the sung pitch falls between the semitones
  (unclear pitch: the right chord is among the 3 shown on only 47% of beats; see "When it fails").

**We would withdraw the recommendation** if, on new songs: the right chord is among the 3 shown on less than
70% of beats; or the users' recordings differ from what we tested (a full mix instead of the voice alone, a
studio vocal that behaves differently from our Demucs stems, other genres); or producers stop checking the
CHECK bars (the tool is then wrong on about half the bars it outputs).

**One decision traced from first finding to the recommendation: sus chords.**
1. *Initial finding*: sus and power chords are about 10% of confident labelled beats, but the labeller
   gets them right only 26-38% of the time, so the first model kept 24 major/minor chords.
2. *Label check* (`src/sus_label_check.py`, `outputs/sus_label_check*.json`): the 26-38% measured how
   often a true sus chord gets noticed, not how often a sus label is right. On synthetic songs with known chords,
   after separation, sus labels are right on 151 of 186 beats (81%; major/minor 87%); power chords only 36-38%.
   So sus labels are good enough to train on, power chords are not.
3. *Follow-up evidence* (`src/neutral_third_vocal.py`): on beats labelled sus or power chord, the singer's
   third is neutral (between minor and major) 21-27% of the time, against 8-9% on major/minor beats: the voice
   does carry a hint.
4. *Follow-up test* (`src/train_sus.py`, 18 networks, same reciter cross-validation): a 36-chord model
   (24 + sus) never learned to say sus (11 of 297,109 beats, 0% of sus beats found; P(sus) AUC 0.56-0.69) and
   was no better on major/minor (43.7% vs 43.9%).
5. *Decision*: keep 24 chords; sus and power chords become a producer's voicing choice, not a prediction.
6. *Effect on the recommendation*: "keep working by hand when the song needs sus or power chords" (above).
7. *What would change it*: a model that finds sus from more than the voice (e.g. the bass line), or
   producer-made labels showing that sus is predictable from the voice.

A second trace changed the model: on the first 29 test songs, training on 2,034 instead of 723 songs looked
worse (not adopted); the reciter cross-validation on 759 songs showed +2.8 points, so the plugin
switched to the 2,034-song model.

## How it works

| Step | What | Script |
|---|---|---|
| 1. Data | ~7,400 studio latmiyat; source separation with Demucs (htdemucs) into vocals / bass / drums / other | `src/separate.sh`, `src/fast_process.sh` |
| 2. Beats | beat grid from the drum stem (60-125 BPM) | `src/beats.py` |
| 3. Labels (automatic) | chord per beat from the separated pads ("other") + bass stems; only confident beats are kept | `src/label_chords.py`, `src/labels_v3.py` |
| 4. Features (input) | per beat: 24-bin quarter-tone pitch histogram of the vocal (pYIN) + voiced share + loudness | `src/extract_features.py` |
| 5. Split | by reciter: validation and test reciters never appear in training | `src/make_split.py`, `src/make_cv.py` |
| 6. Model | Dense 26→64 + ReLU, bidirectional GRU (2 layers × 64), linear head per key rotation (24 major/minor chords, key-independent), ~126k parameters; generalized cross-entropy loss (q = 0.7, robust to wrong labels); Adam; early stopping; 3-seed ensemble | `src/night.py` |
| 7. Decoding | progression model (Viterbi over chord transitions learned from the training labels) | `src/progression.py` |
| 8. Evaluation | exact, root, "acceptable" (a close chord containing the sung note), top-3; baselines; McNemar; cross-validation by reciter | `src/night_final.py`, `src/acceptable.py`, `src/cv_eval.py` |
| 9. Plugin | JUCE VST3; runs the same model through a helper | `plugin/`, `src/plugin_helper.py` |

## Results (rubric 6)

**Plugin model: gcev5, trained on 2,034 songs.** Fair accuracy (reciter cross-validation, 759 songs,
41 reciters, see below): **44.0% exact, 58.0% acceptable, 76.6% top-3** (the network's 3 best chords per beat; with the decoder's 3 shown chords it is 76.3%, used below), about 25 points above the baselines.

First evaluation (gcev3, 723 training songs, 33 reciters) on the fixed test set: 29 songs by 6 reciters the
model never heard. These reciters turned out easier than average, so these numbers are optimistic.

| Rule | Model | Best no-learning baseline | Random |
|---|---|---|---|
| Exact chord | **53.2%** | 22.8% | 4.2% |
| Acceptable (exact, or a close chord containing the sung note) | **67.1%** | 37.0% | 10.1% |
| Right chord among the top 3 | **84.1%** | – | 12.5% |

- The labels are automatic (pads and bass stems), so these numbers are agreement with imperfect labels.
- Only 62% of the label chords contain the note sung most on that beat: the same melody often fits
  several chords, which caps exact-match accuracy.
- A wider model, stricter label filters and sub-beat inputs gave no clear gain. More data (2,034 songs) looked
  worse on these 29 songs but helps by +2.8 points under cross-validation (below); see the lab log.
- 95% range of the test score by resampling songs: about 47-60%: 29 songs from 6 reciters is a small test.

### Cross-validation by reciter (every song tested once)

5 folds over all 766 songs of the 723-song set (41 reciters); each song is predicted by a model that never
heard its reciter (each fold trains on ~570 songs). 759 songs have labelled beats.

| Rule (all 759 songs, our labels) | Model | 95% range (songs) | Best no-learning baseline |
|---|---|---|---|
| Exact chord | **41.2%** | 39.5-42.8 | 18.6% |
| Acceptable | **55.8%** | 54.4-57.3 | 31.5% |
| Right chord among the top 3 | **69.7%** | – | – |

- The original 29 test songs score 51.3% here (53.0% for the final model, same labels): the original test
  reciters are easier than average, so 53% was optimistic; ~41% is the fairer all-reciter figure.
- Accuracy depends strongly on the reciter: from ~50% (e.g. Ammar Al-Kinani, Basim Karbalaei) to under 25%
  (Ali Bouhamad, Jaafar Al-Kashaami, Hussein Al-Abadi 9%).
- The model stays 23-25 points above the no-learning baselines under every rule.

**More data helps.** Same folds and same test songs, but each fold trained on ~1,550 songs of the 2,034-song set:

| Rule (same 759 songs) | ~570 training songs | ~1,550 training songs | Gain (95% range, by reciters) |
|---|---|---|---|
| Exact chord | 41.2% | **44.0%** | +2.8 (+1.8 to +4.1) |
| Acceptable | 55.8% | **58.0%** | +2.2 (+1.5 to +2.9) |
| Right chord among the network's top 3 (per beat) | 69.7% | **76.6%** | +6.9 |

- Better on 445 songs, worse on 230; 35 of 41 reciters improve.
- The original 29 test songs barely move (51.3% -> 51.6%), which is why the earlier single test said "no gain":
  those 6 reciters are the exception, not the rule.

## When it fails, and why (rubric 7)

Accuracy depends strongly on the reciter (exact chord from 6% to 81% in cross-validation). Three checks on the
759 cross-validation songs, each predicted by networks that never heard its reciter (saved scores, no retraining):

**1. Busy songs are harder** (`src/reciter_gap.py`, `outputs/reciter_gap.json`). Song accuracy against song
properties in `data/dataset.csv`: share of the song on its most common chord +0.27, chord changes -0.24, label
quality (pads fit a chord) +0.21, quarter-tones in the voice -0.16, tempo and beat stability about 0. The best
reciters sing over steady songs (Murtadha Harb: 65% of the song on one chord, 80% exact); the weakest over busy
ones (Ali Al-Delfi: 28%, 31% exact). The links are weak: they explain only part of the gap.

**2. The worst reciter, Hussein Al-Abadi (6%), is not a tuning problem** (`src/abadi_check.py`). By the numbers
above his songs should be easy (one chord on 58% of the song). On 8 of his 19 songs the model's chord sits at one
fixed distance from the label on 89-100% of beats, but a different distance per song: A major for A minor, C major
for A minor (2 of 3 notes shared), G for C. The model, hearing only the voice, picks a chord that fits the melody;
the producer picked another fitting chord and kept it for most of the song, so the whole song scores near 0.

**3. Unclear pitch: a detectable failure group** (`src/inbetween_share.py`, `src/inbetween_fix.py`). Share of the
sung pitch on the in-between (quarter-tone) bins, per song:

| voice on in-between bins | songs | exact | right among the 3 shown | off by exactly 1 semitone |
|---|---|---|---|---|
| 0-15% | 293 | 42.5% | 76.0% | 6.1% |
| 15-25% | 265 | 44.6% | 77.2% | 6.5% |
| 25-35% | 118 | 49.5% | 80.5% | 4.2% |
| 35-45% | 33 | 45.0% | 78.6% | 5.0% |
| **45% or more** | **50** | **26.1%** | **46.8%** | **18.6%** |

- Real quarter-tones are not the problem: 25-35% is the best group, which supports the 24-bin input.
- Above about 45% accuracy halves; the 50 songs come from 20 reciters, so it is the recording, not the singer.
- Cause tested: a recording tuned half a semitone off. Fix: slide the voice one quarter-tone up or down, choose
  the direction without labels (the networks' confidence), rerun the round's networks (52 songs; 50 ordinary songs
  as a control). **The fix fails**: exact 26.3% -> 12.2% (better on 5 songs, worse on 31); even the best of the 3
  versions chosen with the labels reaches only 34.5%. So the cause is not simple detuning; a smeared pitch reading
  (wide vibrato, slides, reverb, music left in the separated voice) is a likely, untested explanation.
- Choosing by the networks' confidence also hurt the ordinary songs (47.8% -> 39.3%): the model's confidence is
  not a reliable sign of being right.
- **Remaining failure and when a human must act:** on these songs the right chord is among the 3 shown on only
  47% of beats, far below the 70% acceptance line. The in-between share needs no labels, so the tool can measure
  it on a new recording and warn the producer to work by hand. Caveat: the 45% line was chosen after looking at
  these same test songs; it should be confirmed on new songs. Printed results: `outputs/pitch_failure_log.json`,
  per-song scores: `outputs/inbetween_fix.json`.

## Approved constraint: distribution shift (rubric 8)

**The constraint: distribution shift, never-heard reciters and new styles.** A producer's next song comes from a
reciter the model has never heard, and possibly from another style. Three conditions, from the realistic one to
the hardest:

| Condition | How it is tested | Effect on task quality |
|---|---|---|
| **never-heard reciter** (the realistic case) | every test number: 5-fold reciter cross-validation, the test reciters are never in training (41 reciters, 759 songs) | right chord among the 3 shown 76.3% (44.0% exact); per reciter 17% to 96%; 33 of 41 meet the 70% line. Which reciter matters: in the same cross-validation, the 6 reciters of our first fixed test score 51.3% exact against 41.2% for all 41 (723-song recipe) |
| **another style, same maqam** (difficult) | golden set below: Bayati songs that are not latmiyat, by singers outside our data | finds the home chord, but stays on it: exact = "always the home chord" (66.2% and 31.3%); the 3 options still reach 73.1% and 70.1% |
| **a maqam switch inside the song** (operating limit) | maqam-switch test below | the model follows the dominant maqam (Kurd) for the whole song: outside what the tool can do |
| unclear pitch (voice between notes 45% of the time or more) | [rubric 7](#when-it-fails-and-why-rubric-7), 50 songs | among the 3 shown falls to 46.8%: below the line |

**Where the system remains useful (from these trade-offs):** latmiyat by reciters it has not heard, one maqam per
song, a clear vocal: as a first draft whose 3 options hold the right chord about 3 beats in 4. In other Arabic
styles: only as a short list (it gets the key, not the changes). Not for songs that switch maqam or for
unclear-pitch recordings: there the producer works by hand (the share of unclear pitch can be measured without
labels; the plugin does not warn about it yet).

### Golden set: same maqam, other styles

Every training and test song is a latmiya, but a producer's next song may not be. The golden set keeps what the
model knows (maqam **Bayati**, major/minor chords, one solo singer, studio recordings) and changes only the style.
Maqam and rhythm of each song come from published sources; none of the singers is among our 42 reciters.
Same chain as the training data (Demucs, beats from the drums, automatic answer key from the pads and bass), and
the model hears the separated **voice only**, through the same code as the web page (`src/golden_set.py`).

| Song | Style | Answer key (confident beats) | Exact | Among the 3 shown | "Always the home chord" (uses the answers) | Beats off the home chord: among the 3 shown |
|---|---|---|---|---|---|---|
| Taghayyar El Waqt (Ahlam) | Gulf pop | 49% | 66.2% | 73.1% | 66.2% (Em) | 20.6% (68 beats) |
| Ala Dalouna (Alaa Zalzali) | Levantine folk / dabke | 36% | 31.3% | 70.1% | 31.3% (Bm) | 56.5% (92 beats) |
| Saaloni El Nas (Fairuz) | classic Lebanese | **9%: not scored** | - | - | - | - |

**What it shows:**
- **The model finds the right home chord in a new style** (Em, Bm), from the voice alone.
- **It does not follow the chord changes there**: it picks the home chord on every bar. Its exact score equals
  "always the home chord", and on beats whose answer is another chord it is never exact. Measured on the raw
  network output per beat, it leaves its main chord on 0.2% (Taghayyar) and 4.9% (Dalouna) of beats, against
  34.7% on the 990 latmiya test songs (median 34.4%; only 5% of latmiya songs stay under 2%).
- On latmiyat the model does more than find the key: it beats "always the home chord" by 2.1 points on the
  validation reciters (47.5% vs 45.4%) and by 6.9 on the first 29 test songs (53.0% vs 46.1%,
  `outputs/acceptable.json`).
- **Conclusion: finding the key carries over to other Arabic styles; following the chord changes does not.** The 3
  options still reach the 70% line on both scored songs, so the tool stays useful as a short list. To follow
  changes in other styles, training songs in those styles are needed.
- **The answer key itself has a limit:** on the Fairuz / Ziad Rahbani arrangement (open, drone-like piano and bass;
  the recording is also about 25 cents sharp) only 9% of beats have a confident major/minor chord, against about
  half in latmiyat. This song needs a human answer key (a chord chart or a producer's ear).
- **Two other style effects found:** Ahlam's Gulf rhythm makes the two beat trackers disagree by exactly 4:3
  (73.4 vs 97.8 bpm); Saaloni's drums are very quiet (3% of the sound), yet both trackers agree (99 bpm).

**Limits:** 2 scored songs (335 scored beats), so this is a warning, not a measured rate; automatic labels, as
for every number in this README; bar lines unknown (all 4 bar starts give the same picture: exact 66.0-66.2% and
31.3-32.8%). Results: `outputs/golden_set.json`.
Rerun (audio not in the repository): put the MP3s in a folder, then
`PYTHONUTF8=1 python src/golden_set.py <folder> [--latmiya-cache <dir with cv2034_f*.npz>]`.

#### Maqam-switch test

The tool assumes one maqam per song (the constraint above). To see what happens when a song switches, we took
"Marrat Sana w Nuss" by Basim Al-Karbalaei. A web answer (not verified) says it is in maqam **Kurd** and moves to
**Hijaz** in the verses, back to Kurd in each chorus. Basim is one of our 42 reciters (training data), so this song
checks the switch, not accuracy. Same chain as the golden set, voice only (`src/golden_set.py`, `SONGS`).

How a switch would show: on the tonic A, Kurd and Hijaz differ by one note, the third: **C** in Kurd, **C#** in
Hijaz. A Hijaz verse would make the voice sing C# and the band play A major. We scanned the song every 8 beats
(about 5 s, short enough for one verse; `third_scan`):

| What we measured (93 windows of 8 beats, 7.9 minutes) | Result |
|---|---|
| maqam guess per minute (`src/maqam.py`) | Kurd on A in all 8 minutes |
| share of the voice's pitch on C (Kurd) / on C# (Hijaz) | 26.6% / 0.1% on average; C# never above 1.2% in a window |
| windows where the voice sings more C# than C | 0 of 93 |
| answer-key beats on A major (the Hijaz chord on A) | 2 |
| answer key's main chord per window | C 48, Am 20, Dm 8, Gm 7, F 4, A 1 |
| model's main chord per window | Am 82, C 6, Bb 5 |
| exact / among the 3 shown (whole song) | 24.0% / 63.4% (latmiya test songs: 44.0% / 76.3%) |

**What it shows:**
- **The model was not able to distinguish the shift between the two maqamat**: it took the most dominant one in
  the recording, Kurd, and followed it for the whole song.
- **The model kept the right key** (Am, which has the same notes as the answer key's C) but stayed on it while the
  band moved between C, Am, Dm and Gm: the same "stays on the home chord" weakness as on the golden set, here on a
  latmiya by a reciter it was trained on.
- **So the constraint holds: one maqam per song.** Measuring it further needs songs whose switch a producer has
  marked (where and to which maqam). Results: `outputs/golden_switch.json`.
Rerun: `PYTHONUTF8=1 python src/golden_set.py <folder> --only marrat_sana_wnoss_bassem --out golden_switch.json`.

## The current practice, as a baseline (rubric 3 and 6)

Today a producer plays the vocal and tries chords until one fits the notes sung. `src/melody_baseline.py` does
the same without learning: in each bar, every one of the 24 chords is scored by how much of the sung pitch falls
on its root, third and fifth (minus a penalty for notes outside it, plus a small minor-chord bonus), and the 3
best are shown, like the model's chord + 2 alternatives.

- **Same cases and information:** the same 759 test songs and 274,069 labelled beats, the same vocal pitch
  histogram (the model's only input), the same bars, scored with the same function (`src/producer_view.py`).
- **Effort favours the rule:** 192 settings tried, and the best is chosen *on the test songs themselves*; the
  model's settings were chosen on validation reciters. The median setting reaches 46.8%, the worst 41.2%.

| Same 759 songs, 41 reciters | Rule (best setting) | Model | Gain (95% range by reciters) |
|---|---|---|---|
| right chord among the 3 shown | 54.5% | **76.3%** | **+21.8 points** (+19.9 to +23.3) |
| exact first choice | 29.4% | **44.0%** | **+14.6 points** (+12.9 to +16.1) |
| a CHECK bar is wrong / any bar is wrong | 80.9% / 70.8% | 71.2% / 56.0% | |
| reciters meeting the 70% line | 2 of 41 | **33 of 41** | |

The model is better on 682 songs, the rule on 64; better for 40 of 41 reciters. The older no-learning baselines
(tonic chord 17.5%, chord of the local melody 18.6% exact) are weaker than this rule. Why the gap: the same
melody fits several chords (only the third separates major from minor, and it is often not sung, or sung
between the two); the model learned from 2,034 songs which of the fitting chords producers actually play, and
how chords follow each other. Results: `outputs/melody_baseline.json`.

## Design decisions: what each choice adds (rubric 4)

Each choice was tested by changing one thing at a time, chosen on validation reciters, then checked once on
held-out reciters (details in the lab log below). Seed-to-seed spread alone is 0.5-0.9 points, so we use
3-seed ensembles and paired tests.

| Choice | Compared against | Result | Kept? |
|---|---|---|---|
| 24 quarter-tone bins | 12 semitone bins, same model | validation 46.0% vs 44.8% exact | **24 bins** |
| GCE loss (robust to wrong labels) | ordinary cross-entropy | test 50.4% vs 45.4% exact, McNemar p < 1e-36, 21 of 29 songs better | **GCE** |
| small BiGRU (126k parameters) | GRU 256x3 | the big one memorises: training 96.6%, validation falls 45.7% -> 37.2% | **small** |
| | wider GRU, Transformer, MLP, logistic regression, boosted trees | Transformer 47.5%, MLP 41.2%, logistic 39.5%, trees 25.4% (test; GRU 50.4%) | **GRU** |
| | pretraining on 909 pop songs (POP909) | validation 45.4% vs 47.1%: no gain | no |
| pitch histogram input | CNN on the raw vocal-stem spectrogram | 76% on validation, but **rejected as leakage** (see rubric 5) | **histogram** |
| | MERT audio embeddings | 34.6% (cannot be transposed by key) | no |
| more songs (2,034) | 723 songs, same 759 test songs | +2.8 points exact (+1.8 to +4.1 by reciters), 35 of 41 reciters better | **2,034** |
| 24 chords | 36 chords (+ sus) | sus never predicted (11 of 297,109 beats); 43.9% vs 43.7% | **24** |
| repeat-aware decoding | plain decoding | +0.3 point exact: real but small | optional |

The simplest model that worked was kept: a bigger network, other architectures or pretrained audio models did
not beat a 126k-parameter GRU on the same inputs; what helped was the input (quarter tones), the loss (noisy
labels) and more data.

## Data and test validity (rubric 5)

- **Source.** About 7,400 studio latmiyat from the reciters' official YouTube channels, separated with Demucs
  (htdemucs) into voice, bass, drums and the rest. Songs with no chords at all (voice + percussion; pads fit
  about 0.55) were excluded by a survey (`data/dataset.csv`). 2,077 songs with usable labels are used.
- **Labels** (`src/label_chords.py`): one chord per beat read from the pads and bass stems, not from the voice.
  On synthetic pads with known chords, put through Demucs under real songs: 58% exact, 75% root; keeping only
  confident beats (about half): 82% exact, 97% root. Accuracy numbers are agreement with these labels. A second
  answer key (beats where the Chordino and BTC labellers agree) gives the same picture (48.1% vs 44.0%).
- **Split by reciter.** Validation and test reciters never appear in training. The final number comes from a
  5-round reciter cross-validation (`data/cv/fold*_v5.json`): each of the 759 test songs (41 reciters) is
  predicted by networks that never heard its reciter. Major offset and decoder weight are chosen on each round's
  validation reciters; chord moves are fit on its training labels.
- **Leakage checked directly** (`src/bleed_test.py`): a CNN on the separated voice scored 76%, suspiciously high.
  On 12 synthetic excerpts separated *with* and *without* pads it scored 35.3% vs 10.6%: it was reading the pads
  that Demucs leaves in the voice stem. It was rejected. Our histogram model: 10.9% vs 10.4%, so it does not read
  pad leakage. Link lists of held-out reciters are kept apart (`data/links_more/heldout_*.txt`).
- **Selection risk.** The first fixed test (29 songs, 6 reciters) was reused for many decisions and turned out
  easier than average (53% vs 44%); cross-validation replaced it. One choice was made on the cross-validation
  songs themselves (2,034 vs 723 training songs, two candidates); its gain has a clear 95% range (+1.8 to +4.1).
- **Same information as at the point of use.** The model sees only the voice and a beat grid, as in Cubase
  (the plugin takes the grid from the host). The plugin's full capture of a 12.8-minute test song scored 49.3% vs
  48.6% for the evaluated pipeline; the stand-alone demo, with the plugin's decoding, scored 48.4% vs 50.6% on 5
  real vocals (`demo/real_vocals_check.json`). Not tested: a studio vocal recorded alone is cleaner than a Demucs
  stem, the input the model was trained and tested on.

## Responsible ML (rubric 9)

| Topic | Evidence from our system | Who could be harmed | Protection | What remains |
|---|---|---|---|---|
| **Bias / fairness**: quality depends on the reciter | exact 6% to 81%, right chord among 3 shown 17% to 96% per reciter; 33 of 41 reciters meet the 70% line | producers working with the 8 weaker reciters lose time; those reciters' styles get worse accompaniment | the recommendation names them; CHECK marks (below) | measured below: the protection is weakest for them |
| **Robustness / distribution shift** | unclear-pitch recordings (7% of songs) halve accuracy; the tempo estimate was 1.4-2.1x off on real vocals; trained on Demucs stems | a producer who trusts a bad result | refusal of silence and noise (`tests/`), a tempo warning, the unclear-pitch share can be measured without labels | the unclear-pitch warning is measured but not yet in the plugin; full mixes are not supported |
| **Human oversight** | 44% exact: most bars still need a producer's ear | listeners, if wrong chords go out unchecked | suggestions only; 2 alternatives and CHECK marks per bar; the producer locks, edits or ignores every chord | a producer who skips checking gets about 1 wrong bar in 2 |
| Cultural fit and consent (not in the course list, but real here) | Western major/minor on maqam singing: the neutral third is sung on 21-27% of sus/power-chord beats; the training songs are commercial recordings used without the reciters' consent | the tradition (harmony drifts Western if accepted blindly); reciters and studios | sus and power chords stay the producer's choice; no audio is shared (features and models only; the demo uses a synthetic voice) | the models are still built from their recordings |

**The most consequential risk, checked: does the protection work for the weaker reciters?**
(`outputs/producer_view.json`, 759 songs, grouped by whether the reciter meets the 70% line)

| | 33 reciters at or above 70% (581 songs) | 8 reciters below 70% (178 songs) |
|---|---|---|
| right chord among the 3 shown | 78.6% | 60.4% |
| a CHECK bar is wrong / any bar is wrong | 69.7% / 53.8% | 76.3% / 70.1% |
| a wrong CHECK bar is fixed by an alternative | 62.1% | 45.7% |
| exact after checking 10 CHECK bars (time order) | 46.3% -> 50.3% (49.2%) | 28.8% -> 37.0% (36.5%) |

CHECK marks point to errors for everyone, but for the weaker reciters most bars are wrong anyway (70%), and the
alternatives hold the fix less than half the time. **The protection is weakest where it is most needed**, so the
working protection for them is the recommendation itself: work by hand, or use the tool only as a sketch.

## How to check our results (rubric 13)

**Without any data (about 1 minute, any computer):**
```bash
pip install -r requirements.txt
python src/check_results.py --demo        # recomputes 14 README numbers from the saved per-song results: all agree
python -m unittest tests.test_demo tests.test_api tests.test_web -v   # 32 tests: known answer, refusals, full-song warning, API, web page
```
`check_results.py` recomputes, from per-song counts: 44.0% exact (41.1-46.3% by reciters), the baselines (17.5%,
18.6%; the melody-fit rule 54.5% among 3, 29.4% exact), 76.3% among the 3 shown, 33 of 41 reciters meeting the 70% line, CHECK precision (71.2% vs 56.0%), the
+2.8-point gain from more data, and the example vocal (10/16 exact, 16/16 among the 3 shown).

**With the data** (features and labels of the 2,077 songs, about 0.1 MB per song; not in the repository because
they come from copyrighted recordings):

| Result | Command | Inputs | Expected |
|---|---|---|---|
| cross-validation table (44.0%, baselines, per reciter) | `python src/cv_eval.py cv2034` | `data/cv/fold*_v5.json`, 15 networks `models/exp/night_cv2034_f*_s*.pt` | identical: the decoding is deterministic (`src/repeat_decode.py` reproduced every song's official result exactly, `outputs/repeat_decode_baseline.json`) |
| retrain those 15 networks | `python src/run_cv_pool.py cv2034 _v5` (about 2 h 15 min on an M2 Ultra) | `data/split_v5.json`, folds | within about 1 point: seed-to-seed spread is 0.5-0.9 points per network |
| producer view (76.3%, CHECK) | `python src/producer_view.py` | the same networks | identical |
| failure analysis | `src/reciter_gap.py`, `src/inbetween_share.py`, `src/inbetween_fix.py`, `src/abadi_check.py` | the same | identical |
| plugin model (gcev5) | `SPLIT=split_v5.json python src/night.py gce --tag gcev5` (3 seeds), `src/export_gcev5.py` | `data/split_v5.json` | within the seed spread |

The lab log below records each run with its date and settings.

## Test it yourself (rubric 10 and 11)

Four ways in, from the quickest. All of them run the same analysis and model (`src/plugin_helper.py`: pYIN pitch
histogram per beat, the 2,034-song model gcev5, 3 networks averaged, chord-move decoding). Setup for all:
```bash
git clone https://github.com/mohamadk2006/LatmiyaChords.git && cd LatmiyaChords
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt     # Python 3.12 or newer, about 5 minutes
```

### 1. Web page (any OS)
```bash
.venv/bin/uvicorn api.app:app --port 8000          # or: docker build -t maqam2chords . && docker run --rm -p 8000:8000 maqam2chords
```
Open http://localhost:8000.
- **Try the example**: runs `demo/example_vocal.wav` (a synthetic voice over a known progression, no copyrighted
  audio) and scores it against its true chords. **Expected: 10 of 16 bars exact, 16 of 16 among the 3 shown**;
  bars 3 and 4 are wrong and both are flagged CHECK.
- **Your own vocal**: upload a voice-only recording (WAV, MP3, FLAC, M4A, OGG, AIFF), give its tempo and the time of
  a bar's first beat; you get one chord per bar, 2 alternatives, CHECK marks, a MIDI file and a CSV chord sheet.
  A full song (voice + band) is accepted but flagged with a warning: the model was trained on separated voices.
- The API alone: `curl -F file=@demo/example_vocal.wav -F bpm=90 http://localhost:8000/analyse` (JSON with bars,
  MIDI as base64, CSV); `curl http://localhost:8000/health`.

### 2. The plugin in Cubase (macOS 12 or newer, Apple silicon or Intel)
A ready-made build is in the repository (`plugin/dist/`), so nothing needs compiling:
```bash
bash plugin/install_mac.sh
```
It creates `.venv` if needed, copies the plugin to `~/Library/Audio/Plug-Ins/VST3/`, tells it where this folder is
(the plugin runs the model through this folder's Python), and checks the model on the example vocal (prints
`10/16 bars exact, 16/16 among the 3 shown`). Then in Cubase:
1. Studio > VST Plug-in Manager: rescan. New empty project, **tempo 90 BPM, 4/4**.
2. Import `demo/example_vocal.wav` on an audio track **at bar 1**; insert **LatmiyaChords** (folder EECE490) as an
   insert effect on that track.
3. Press **Capture**, play from bar 1 to the end of the clip (43 s), stop; press **Analyse** (a few seconds).
4. **Expected:** bars 1-16 read `Am C Dm Dm G G G C F F E E E Am E E`; the true chords are
   `Am Am Dm Dm G G C C F F E E Am Am E Am`, so **12 of 16 bars exact** (the plugin decodes on Cubase's own bar
   grid, which is why it differs from the web page's 10 of 16). Click an alternative to choose it (the bar
   locks and its neighbours re-decode); every click plays the chord.
5. **Drag chords** onto an instrument track at bar 1 (or **Save MIDI**), **Drag bass** onto a bass instrument.
6. A real song: use a separated vocal (Cubase 15 stem separation, or
   `.venv/bin/python -m demucs --two-stems vocals song.mp3`), set the project tempo to the song (Cubase's Tempo
   Detection on the full mix), then steps 2-5.

The whole plugin path is also tested without Cubase by a host program that loads the installed VST3, plays the
example through it with a simulated transport, analyses, locks, undoes, writes MIDI and saves/restores the
project (`plugin/Tests/HostTest.cpp`; needs a build from source, see `plugin/README.md`):
`END-TO-END TEST PASSED`, and `src/plugin_parity.py` confirms the C++ decoding equals the Python one (17/17 bars).

### 3. A fresh song of your choice, with an answer key
To check the model on a song we never saw, without trusting our labels: put one or more studio latmiya MP3s in a
folder (for example `yt-dlp -x --audio-format mp3 -o "<folder>/%(id)s.%(ext)s" <YouTube link>`, needs ffmpeg),
then
```bash
.venv/bin/python src/golden_set.py <folder> --out my_test.json
```
For each song it runs our whole data chain (Demucs separation, beats from the drums, the answer key from the
band's pads and bass), gives the model **the voice only**, and prints exact, among the 3 shown and the "always the
home chord" baseline on the confident beats (a few minutes per song on a laptop). **Expected** for a latmiya by a
reciter outside our training data: about 44% exact and 76% among the 3 shown on average, with a wide spread (17%
to 96% among 3 per reciter); a song with too few confident beats is reported "not scored". The separated voice is
then in `<folder>/stems/htdemucs/<song>/vocals.wav`: upload it to the web page or load it in Cubase to see the
same song bar by bar. (Use `--out` with a new name: `golden_set.json` holds our own golden-set results.)

### 4. Command line
```bash
.venv/bin/python src/demo.py demo/example_vocal.wav --bpm 90 --midi chords.mid --csv chords.csv
```
Same output as the web page in the terminal (details in `demo/README.md`). On 5 real test vocals the demo scores
48.4% exact vs 50.6% for the same songs in the cross-validation (`demo/real_vocals_check.json`).

### End-to-end reliability (rubric 11)
`python -m unittest tests.test_demo tests.test_api tests.test_web -v` runs 32 tests; the demo's 16 cases are
recorded with expected and observed behaviour in `outputs/reliability_tests.json`:

| Kind | Cases | What the user gets |
|---|---|---|
| ordinary | known-answer example, CSV sheet, voice alone (no warning) | chords, MIDI, sheet; 10/16 exact, 16/16 among 3 |
| repeated use | the example run again | identical chords and alternatives on every run |
| difficult | wrong tempo (45 instead of 90 BPM) | runs (the tool cannot know), bars twice as long: 5 of 8 bars still match; the tempo is the producer's to set (the plugin reads it from Cubase) |
| difficult | silence, white noise, a 2-second clip | **refused**, exit code 2 / HTTP 400, one sentence: "no singing detected ... is this a vocal track?", "shorter than 2 bars" |
| difficult | a full song (voice + band) instead of the voice | runs, with a **warning** to separate the voice first |
| bad input | missing file, folder, text file, empty or corrupt WAV, 500 BPM, bad beat-times file | **refused** with the reason; never a crash or a traceback |

Recovery: a refusal says what to change (a vocal track, the right tempo, a longer clip); the full-song warning
says to separate the voice; in the plugin, the CHECK marks point to the bars most likely wrong (a CHECK bar is
wrong 71% of the time, an average bar 56%) and every bar can be fixed with one click on an alternative.
The white-noise case first produced chords; the pitch-focus refusal was added after this test found it.
Speed: a 5-minute vocal takes about 12-15 s on a laptop CPU (`src/fast_pyin.py`: librosa's pYIN with a compiled
loop, same pitch track, 17.0 -> 11.7 s).

## Team and contributions

Two students, EECE 490, Fall 2026-27. **Both:** the idea and the problem framing.

**Mohamad Kachakech** (GitHub `mohamadk2006`): data collection (reciters' channels, download, Demucs separation,
the chord-free survey), beat tracking, the automatic chord labels, the pitch features, the model and its training
(GRU, GCE loss, ensembles, the major offset, the chord-move decoder), the model and input experiments of the lab
log, the reciter cross-validation (723 and 2,034 training songs), the Cubase plugin (JUCE VST3), the neutral-third
study (`src/neutral_third_vocal.py`), and running the 36-chord training on his Mac.

**Chaza Kazem** (GitHub `ChazaK`):
- the sus label check (`src/sus_label_check.py`) and the 36-chord model and its evaluation (`src/train_sus.py`);
- repeat-aware decoding (`src/repeat_decode.py`) and the producer view (`src/producer_view.py`: right chord among
  the 3 shown, CHECK marks, review order);
- the user, the acceptance condition and the recommendation (top of this README);
- the stand-alone demo (`src/demo.py`, `demo/`), the web page and API in Docker (`api/`, `Dockerfile`), and the
  reliability tests (`tests/`, 32 tests; found and fixed the white-noise failure; full-song warning);
- the failure analysis (`src/reciter_gap.py`, `src/abadi_check.py`, `src/inbetween_share.py`,
  `src/inbetween_fix.py`), Responsible ML, the design-decision and data-validity summaries, and the results check
  (`src/check_results.py`);
- repairs of older scripts for a fresh checkout.

The commit history on GitHub shows who wrote each change.

## Repository layout

```
src/        all scripts (pipeline, training, evaluation, plugin helper); each file starts with a docstring
api/        serving: FastAPI app (app.py), web page (static/index.html + app.js), serving requirements; Dockerfile at the root
plugin/     JUCE VST3 source (Source/, Tests/, CMakeLists.txt), ready-made build (dist/) and its installer (install_mac.sh); JUCE itself is not included
models/     trained models (gcev5_s*.pt = plugin model; gcev3_s*.pt, gce_s*.pt = earlier models kept for the lab log) + decoder tables
data/       split*.json (train/val/test by reciter), cv/ (cross-validation folds), dataset.csv (song survey)
outputs/    evaluation results (*.json, evaluation.md)
demo/       standalone demo: example vocal with its known chords, real-vocal check
tests/      reliability tests of the demo, the API and the web page (python -m unittest tests.test_demo tests.test_api tests.test_web)
reports/    related work and experiment reports
```

Layers: data processing `src/extract_features.py`, `src/plugin_helper.py` (pitch histogram per beat, beat grid);
model logic `src/train_chords.py`, `src/night.py`, `src/progression.py`; evaluation `src/cv_eval.py`,
`src/producer_view.py`, `tests/`; serving `api/` (web + API), `src/demo.py` (command line), `plugin/` (Cubase).

Not included: audio, separated stems and per-song features/labels (copyrighted recordings, ~10 GB),
the Python environment, JUCE and third-party tools (BTC, Chordino/NNLS-Chroma, MERT, POP909, Hooktheory).

## Setup

```bash
python3.14 -m venv .venv && .venv/bin/pip install -r requirements.txt
# plugin from source (macOS, Xcode): JUCE 9.0.6 in plugin/JUCE, then
git clone --depth 1 --branch 9.0.6 https://github.com/juce-framework/JUCE.git plugin/JUCE
cmake -S plugin -B plugin/build -G Xcode -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64" -DCMAKE_OSX_DEPLOYMENT_TARGET=12.0 -DLATMIYA_TESTS=ON
cmake --build plugin/build --config Release      # installs ~/Library/Audio/Plug-Ins/VST3/LatmiyaChords.vst3
```
The ready-made build (`plugin/dist/`) and `plugin/install_mac.sh` skip this step. Working with the full data (audio,
stems, labels on the external drive): `SETUP.md`.

Scripts use paths relative to the project; a few batch scripts also point to an external drive
(`EXT` in `src/fast_process.sh`), change it to your own data location.

---

# Lab log (day by day)

A record in date order, kept as it was written: later entries can overturn earlier ones (the main case: the
2,034-song model, first "not adopted" on 29 test songs, then adopted after the reciter cross-validation). The
sections above this line are the current state.

Goal: given an Arabic vocal stem (modern studio latmiya), generate matching MIDI chords.

## Folder layout

```
project/
├── src/
│   ├── analyze_track.py      # full-mix diagnostic: pitch, quarter tones, tonic, figure
│   ├── separate.sh           # Demucs on every file in data/raw/ (skips done ones)
│   ├── analyze_stems.py      # chord check on the separated pads + bass stems
│   └── chords_from_vocal.py  # rule-based baseline: vocal -> chords -> MIDI
├── data/
│   ├── raw/                  # downloaded latmiyat (original format, coursework use only)
│   ├── stems/htdemucs/<track>/{vocals,drums,bass,other}.mp3
│   └── dataset.csv           # one row per track: reciter, maqam, chord-label quality
├── outputs/
│   ├── figures/              # *_analysis.png from analyze_track.py
│   └── midi/                 # predicted chord MIDI files
└── .venv/                    # Python env (librosa, demucs, pretty_midi)
```

## Workflow for new tracks

```bash
# 1. put files in data/raw/, then separate
src/separate.sh
# 2. full-mix diagnostic (figure -> outputs/figures/)
.venv/bin/python src/analyze_track.py "data/raw/<file>.mp3"
# 3. chord check on the stems
.venv/bin/python src/analyze_stems.py "data/stems/htdemucs/<track>"
```

## Findings so far

- Chords in studio latmiyat are quiet pads (9–17% of loudness) under the voice.
  Full-mix analysis misses them; **always separate with Demucs first**.
- Pads-stem chord fit: real chords ≈ 0.75–0.83; chord-free vocal control = 0.55.
- 100-track survey (outputs/report.md): 64 tracks have chords (20.3 h), 35 are
  voice + percussion only (fit ≈ 0.55, pads ≤ 4% of loudness). Rebuild the CSV
  with `src/analyze_all.py` then `src/build_dataset.py`.
- Librosa default beat tracking is unreliable here (49-287 BPM). Use `src/beats.py --all`
  (drum stem, 60-125 BPM, tempo path over time) -> data/beats/*.json; check by ear with
  `src/click_check.py`. Not yet validated against a known tempo.
- Chord labels: `src/label_chords.py --all` -> data/labels/<track>.csv (per beat: chord,
  confidence, bass; maj/min/sus2/sus4/5/N). Measured with `src/synth_benchmark.py`
  (known synthetic pads under real chord-free latmiyat, through Demucs): 87% exact on
  clean pads, 58% exact / 75% root after Demucs (held-out half); keeping beats with
  confidence > 0.08 (about half) gives 82% exact / 97% root. Synthetic timbres only.
  htdemucs_ft was no better.
- Model: `src/extract_features.py` -> data/features, `src/make_split.py` (frozen
  split by reciter, data/split.json), `src/train_chords.py` (baselines / train / eval),
  `src/predict_midi.py`. First result on 6 unseen reciters, against confident labels only:
  42% exact chord, 67% sharing 2+ notes, top-3 76%; training accuracy only 47%, so the
  limit is the labels/task, not model size. Non-oracle baselines: 21%.
- Timing: labelled chord changes do not follow bars (36% on the best beat-of-4,
  chance 25%; 27% on the drum-accent beat). Bar-level labels + bar-level training
  (`src/make_bars.py`, `src/train_bars.py`) scored lower (38-40%) than the beat model pooled
  per bar (43.5%). Training accuracy stays near 42-47% for every model: the labels do not
  carry learnable change timing. `predict_midi.py --bars` snaps the output to bar lines.
- Labels v2: repetition cleaning + bar starts that follow drift (`make_bars.py`);
  old labels in data/labels_v1, old models models/v1_*.pt. Retraining on v2 gave no gain
  (45.2% v1-trained vs 44.6% v2-trained on the same v2 test labels; 16/13 tracks).
- Evaluation (`src/evaluate.py` -> outputs/evaluation.md): the model called 82% of major
  chords minor. A major-chord offset chosen on validation (models/calibration.json, 0.75)
  lifts major recall 18% -> 50%, macro F1 0.33 -> 0.39, accuracy 44.6% -> 45.1%. Still level
  with the track-majority oracle (15/14 tracks); beats non-oracle baselines on 23-28 of 29 tracks.
- Progression model (`src/progression.py`): key-independent chord-to-chord moves
  learned from training labels (after minor: stay 44%, +8 major 13%, +3 major 10%, +5 minor 9%),
  combined with the GRU by Viterbi, weight chosen on validation (0.25). No accuracy gain on
  test (44.1% vs 44.4%, 13/15 tracks, p=0.15) but half as many chord changes.
  Preferred by ear over the previous version, so it is now the default in `predict_midi.py`.
- Rule-based vocal-only baseline ≈ 26–47% per-beat accuracy, no better than
  "always the tonic chord" (47%) → a learned model is needed.
- Quick wins tested (`src/improve.py`, `src/export_scores.py`; log in
  outputs/improve_results.json, models in models/exp/). Validation chord accuracy, mean over
  seeds (seed-to-seed spread alone is +-0.5 to 0.9 points): current GRU 45.9% (4 seeds);
  + bar position 45.9%; + whole-bar vocal histogram 45.5%; confidence-weighted loss 45.7%;
  soft labels from the labeller's own scores 45.7-46.2% (4 settings). None is a real gain.
  5-seed ensemble (bagging-style averaging): 46.2% vs 46.5% single model at no offset; on test
  44.6% vs 45.1% per beat (17/11 tracks, p=0.11). Bagging lowers variance, but the error here
  is bias (underfitting), so it does not help. Single seeds differ by up to 6 test points, so
  any one-seed comparison in this project is within noise. The macro-F1 curve over the major
  offset is flat (0.289-0.300), so choosing the offset by macro F1 is unstable; accuracy
  falls fast above 0.5. Defaults unchanged (models/gru.pt, calibration.json).
  Conclusion: the per-beat histogram input is the limit -> next step is learned features
  (CNN on the vocal spectrogram).
- CNN front end (`src/extract_cqt.py`, `src/train_cnn.py`, `src/leak_check.py`,
  `src/bleed_test.py`). Same equivariant GRU, input = a 120x8 image per beat (5 octaves x
  quarter tones x 8 steps inside the beat), CNN then octave folding. Trained on GPU (MPS,
  checked equal to CPU to 1e-7).
  * On the raw vocal-stem spectrogram (CQT): validation 76%, training 82%. REJECTED as data
    leakage: on beats where nobody sings it still scored 72% (histogram GRU: 41%), and in a
    controlled test on the 12 synthetic-benchmark excerpts (known chords; vocal stem separated
    from the mix with pads vs from the same excerpt without pads) it scored 35.3% with pad bleed
    and 10.6% on the clean vocal, while the histogram GRU scored 10.9% / 10.4%. The CNN was
    reading pad sound that Demucs leaves in the vocal stem, which a real clean vocal does not
    have. Rule: never feed raw vocal-stem audio to the chord model; test any new input with
    bleed_test.py.
  * On the singer's pitch track drawn as the same image (bleed-proof: 9.7% / 9.3% in the
    bleed test): validation 46.1% +- 0.5 (3 seeds) vs 45.9% for the current model; training
    fit 50.6% vs 49.0%. No real gain, so the test reciters were not scored.
  Conclusion: richer melody inputs, learned or hand-made, do not move the model. Against these
  labels the sung melody explains about 46-50% of beats; the remaining limit is the labels
  (about 82% exact on the confident beats used) and the many-chords-fit-one-melody ambiguity.
- Plugin (`plugin/`, see plugin/README.md): JUCE 9 VST3 for Cubase, stage 1 = capture.
  Records the vocal with the host's tempo and bar grid, runs src/plugin_helper.py (same model),
  shows one chord per bar + 2 alternatives, locking re-decodes the other bars (C++ Viterbi,
  identical to the Python decoder), exports MIDI by drag-and-drop, saves edits in the project.
  Offline test: full capture of a 12.8-min test track, 49.3% vs 48.6% for the evaluated pipeline.
  v2: follows Cubase tempo maps (e.g. from Tempo Detection) and has a bar-shift control.
- Bass line (`src/bass_gate.py`, `src/bass_model.py`). The `bass` label column is filled even
  on tracks with no bass (Demucs bass-stem leakage: 100% of beats on synthetic no-bass items), so a
  track-level gate is used: p90(bass level) / p90(pads level), the labeller's own rule. Synthetic
  check: separates bass / no-bass items 12/12 (no bass <= 0.017, bass >= 1.0). Real tracks: 67/155
  above 0.2, 19 between 0.1 and 0.4 (excluded as unclear); bass tracks = ratio > 0.4 (30 train,
  6 val, 13 test). Where a bass exists, the bass label is right on 98% of beats (synthetic).
  The bass is on the labelled chord's root on 88.6-91.1% of beats (slightly circular: the labeller
  uses the bass as a root vote). Dedicated bass GRU (3 seeds): val 37.0% +- 0.9 vs 33.4% for the
  root of our predicted chord; test 37.6% vs 35.6%, McNemar p = 0.001 but tracks won/lost 6/7 of 13,
  gain mostly from one reciter. Not a reliable improvement, and a separate bass could clash with the
  chords the user picks, so the plugin plays the bass on the chosen chord's root (held, or on every
  beat). Ceiling with correct chords: 91%, so better chords = better bass.
  After the user's Cubase test: bass on beats preferred by ear (now the only mode); bar-shift arrows removed.
- Plugin v3: chord preview (click plays the chord; Play along during playback, never in
  offline export) and Apply to repeats + Undo (`src/repeats.py`: melody context +-2 bars, cosine
  >= 0.8, >= 4 bars apart; same chord 78% train+val / 90% test vs 31-34% random pairs; 34-41% of
  bars have a repeat). C++ repeat search identical to Python on 308/308 bars; all offline tests pass.
- More chord types, measured first: sus/power labels are ~10% of confident beats (5: 6-8%, sus2 2%,
  sus4 2%) but the labeller gets them right only 26-38% of the time on the synthetic benchmark
  (major 60%, minor 62%), so they cannot be trusted as training targets yet.
- Plugin v4: voicing menu (Triad / Full / Spread) + Smooth voice-leading (exported chords and
  preview), bass back to one held note per chord at the user's request. Tests: right pitch classes
  for every chord in all 6 voicing settings; smooth cuts top-voice movement from 10-22 to ~4 semitones.
- Plugin v5: "Apply to repeats" removed from the window at the user's request; "no voice"
  tag moved to the bottom of each bar so it is readable.
- More data? (`src/learning_curve.py`, stopped early at the user's request): 25% of the
  training songs -> validation 42.7 / 43.9% (2 seeds); 100% -> 45.5-46.5% (5 seeds). 4x the data
  gave ~3 points, and training accuracy (47-54%) is close to validation: more songs labelled the
  same way are unlikely to add more than 1-2 points; the label quality is the bigger limit.
- Learning from the user's locks (`src/lock_prior.py`): simulated user fixes the first
  wrong bar, k = 1..8 times; scored on the bars not locked (~3,900 test bars). Song chord prior
  learned from training songs (chosen on validation, w 0.25): test +0.5 to +0.8 points over
  plain Viterbi with locks (e.g. 45.2 -> 45.8% after 4 fixes). Too small to tell from noise;
  not added to the plugin. A combination of three methods looked better on test (+1.6 to +3.3)
  but lost on validation, so choosing it would be picking on the test set.
- Whole-song key as input (`improve.py run --variants song`): the song's mean vocal
  histogram added to every beat (rotated with it). Validation 45.8 / 46.1 / 44.5% (mean 45.5%) vs
  base 46.5 / 45.8 / 45.6% (mean 46.0%) on the same seeds: no gain, so test was not scored.
- Overnight run (`src/night.py`, `src/night_final.py`, `src/ext_eval.py`, `src/labels_v3.py`,
  `src/metrics_std.py`, `src/active_sim.py`; results in outputs/night_*.json). Validation picks, test once.
  - Capacity test: GRU 256x3, no dropout: training accuracy 49.7 -> 68.8 -> 89.6 -> 96.6% at epochs
    5/10/15/20 while validation fell 45.7 -> 37.2%. The model can memorise the labels: size is not the limit.
  - One change at a time, 3 seeds, validation (single models, no offset): control 46.0, function head 46.2
    (3 seeds), blur 46.2, GCE loss 46.1, class reweighting 45.4, 12 semitone bins 44.8 (quarter tones matter).
  - External labellers on the synthetic benchmark (majmin, dev / test half): Chordino 83.2 / 78.5%,
    BTC 74.5 / 69.9%, madmom CNN+CRF 66.0 / 61.4%, our labeller 65.3 / 65.9%. Where Chordino and BTC
    agree: 96.6 / 93.9% right on ~70% of beats. On the 145 real songs our confident labels agree with
    Chordino on 93.7% of beats; Chordino+BTC trusted beats cover 78% of beats (old labels: 42%).
  - Retraining on those labels (labels_v3) did not help on any yardstick (val consensus 44.5 vs 43.9 control).
  - Winner: GCE loss (Lq, q 0.7), 3-seed ensemble, major offset 0 (chosen on validation; GCE beat control
    in exact and macro F1 at every offset). Test, per beat: 50.4% exact vs 45.4% control (old labels),
    50.1 vs 45.2 (consensus); McNemar p < 1e-36; 21 of 29 songs better; 5 of 6 reciters; root 52 vs 46;
    macro F1 0.43 vs 0.34-0.39; top-3 80.6% vs 77.4% (current plugin model) -- but top-3 on validation
    was 75.2 vs 77.9 for control, so that part is less certain. Plugin pipeline (progression 0.25) on test:
    mir_eval majmin 49.9 vs 44.7, root 52.4 vs 46.5, function 60.8 vs 55.6, note-in-chord 55.9 (labels 55.3).
    The plugin helper now uses it (models/gce_s*.pt; delete them to return to models/gru.pt).
  - GCE follow-ups, validation consensus: GCE 46.9, +blur 46.6, q 0.5 46.4, +function 46.3, on labels_v3 45.4,
    q 0.9 43.8: none better, test not used.
  - Active learning (plugin): checking the most uncertain bars first (smallest gap between the two best
    chords) beats left to right: test 59.0 vs 56.8% of bars right after 20 checks (chosen on validation).
    Added to the plugin as a "check" tag on the 3 most uncertain unlocked bars.
  - Not done: Hooktheory pretraining (dataset needs a login at all three sources); madmom on the full corpus
    (2x real time: too slow; synthetic only).
  - Chord variety (after the user's listening test): averaged over songs the new model does not
    use fewer chords than the old (distinct chords per song val/test: old 4.0/4.45, new 4.14/4.62; chord
    changes per bar 13-17% vs 26%), but both use fewer than the labels (5.8). A song-prior correction
    (score - variety x log mean chord probability over the song; src/variety.py) at 0.5 gives 4.9/5.9
    distinct chords with bar accuracy val 47.2 vs 46.8%, test 48.8 vs 49.6%; added to the plugin as a
    slider (default 0.5).
  - Model comparison (reports/Model comparison.md). Exact chord val / test, per beat:
    GCE GRU 47.1 / 50.4 (best); Transformer over beats (night.py tf+gce, 3 seeds) 46.1 / 47.5
    (worse on 20/29 test songs, p ~1e-13); MLP 43.8 / 41.2; logistic regression 42.5 / 39.5, equivariant
    form 43.0 / 41.2; gradient-boosted trees 27.3 / 25.4, equivariant 29.7 / 29.8 (untuned); MERT-v1-95M
    layer-12 embeddings of the vocal stem + GRU (3 seeds) 34.6 / 34.6, no pad leakage (bleed test 12.4 vs
    12.3%), memorises (train 58-71%) because the embeddings cannot be transposed; GRU + MERT average worse
    on val at every weight (45.9 at 0.25), not used (test 50.5, p 0.02).
  - POP909 pretraining (src/pop909.py, src/pretrain.py). POP909 (909 Chinese pop songs, melody +
    chords) converted to our per-beat 24-bin histograms (276k labelled beats, 4.5x ours). Pretrained, then
    fine-tuned on our train songs with GCE (3 seeds). Zero-shot on our validation before fine-tuning:
    18-19% (baseline level). Validation, 3-seed ensembles, exact per beat (own labels / consensus):
    current GCE GRU 47.1 / 46.9; pretrained same-size GRU 45.4 / 45.3; pretrained big GRU (256x3)
    46.4 / 46.7. Single seeds: small 45.9/45.5/45.8, big 44.9/46.8/46.3 (from scratch ~46.1). No gain, so
    test not scored; the bigger model only closes the gap. Hooktheory (also Western pop) is unlikely to
    help much; not pursued.
  - New YouTube candidates: data/links_new.txt / .tsv, 206 links from 23 reciters not yet in the
    dataset, picked by title from official channels (not checked by ear; run the chord-free survey after download).

### Retraining with 22 new reciters (data/split_v2.json)
- 206 new songs downloaded and processed: 75 usable, 53 maybe, 49 not usable, 29 chord-free (stems deleted).
- Training set: 102 old + 128 new songs (yes + maybe); validation and test unchanged. Model `gcev2` (GCE, 3 seeds).
- Bars for the new songs come from full-mix accents (drums stems already deleted); on 20 old songs they agree
  with drum-based bars on 80% of beats. Used only to fit chord transitions.
- Validation (old labels, per beat / progression): 48.3 / 47.8 vs 47.1 / 46.6 for `gce`.
- Test: 50.1 / 48.8 vs 50.4 / 49.4. McNemar on old labels: the old model is right on 924 beats where the new is wrong,
  vs 834 the other way (p 0.03); consensus labels p 0.34. But the new model wins 18 of 29 test songs (loses 10).
  The loss comes mostly from one reciter (Muslim Al-Waeli 50.1 -> 44.4); Qahtan Al-Budairi improves 45.0 -> 47.6.
- Verdict: no clear gain from more data of this kind; the plugin keeps `gce`.

### Big link list (data/links_more/, src/collect_links.py)
- 37 reciter channels listed (metadata only, up to 400 uploads each); kept 2.5-25 min videos, no lectures /
  live streams / shorts, title must name the channel's reciter, nothing already downloaded.
- 9279 links, ~1877 hours (Basim Karbalaei's whole channel listed: 1641 uploads, 1393 kept): 7116 from training-side reciters in part01..part29.txt (250 each, round-robin over
  reciters), 2163 from validation/test reciters in heldout_val.txt / heldout_test.txt (never mix into training).
- Download one part: `LIST=data/links_more/part01.txt src/download_new.sh`.
- Disk: ~7.5 MB mp3 + ~60 MB stems per song, but only ~0.1 MB of features/labels/beats are needed for training.

### Retrain on 723 songs (gcev3)
- Training split `data/split_v3.json`: split_v2 (230) + 493 new songs that pass the same check (labels yes/maybe,
  pads chord fit >= 0.68; val/test reciters excluded). 30 new reciters, 589k training beats. Val/test unchanged.
- Same recipe (GCE BiGRU, 3 seeds, `src/night.py gce --tag gcev3`, SPLIT=split_v3.json), ~67 min per seed with
  processing running. Seed val 0.485 / 0.470 / 0.473.
- Validation (chord acc., progression, consensus labels): current 46.1, gcev2 47.5, gcev3 47.5; per beat 46.9 / 48.3 / 48.8.
- Test, once (gce vs gcev3, progression): consensus 48.9 -> 53.2, old labels 49.4 -> 53.0, v3 labels 43.2 -> 46.1.
  McNemar on consensus: 1180 beats fixed vs 684 broken, p = 2e-30; 20 of 29 test songs better, 8 worse.
  (gcev2, 230 songs, had test 48.6: more data only paid off at this size.)
- Plugin "New model" switch now uses `models/gcev3_s*.pt` + `models/progression_v3.json` (major offset 1.0).

### Checkpoint retrain on 992 songs (gcev4) + wider model probe (widev4)
- `data/split_v4.json`: split_v3 (723) + 269 new songs passing the same check; 33 reciters. Val/test unchanged.
- Only 13% of the songs analysed since split_v3 pass the label check (269 of 2095): 41% have no chord
  instruments (voice + percussion), 46% have pads whose chord fit is < 0.68. Final set expected ~1,500 songs.
- Validation (progression, consensus labels): gcev3 47.5, gcev4 47.2; per beat 48.8 vs 48.3. Seeds 0.482/0.477/0.469.
- Wider BiGRU (128 units, 3 layers, 1 seed, `night.py gce+wide`): val 0.478 (single seed), ensemble-of-1 46.9;
  train accuracy 0.465, the same as the small model: more capacity does not fit the training labels better.
- Decision by validation: no gain, gcev3 stays the "New model"; the test set was not scored for gcev4/widev4.

### Retrain on 2,034 songs (gcev5) - better on validation, worse on test: not adopted (reversed later: the reciter cross-validation showed +2.8 points, and the plugin now uses gcev5)
- `data/split_v5.json`: split_v4 + 1,042 songs that pass the same check after all analysis was done (6,507 songs
  surveyed; 31% usable, 36% chords too unclear, 32% no chord instruments). 34 reciters, 1.66M training beats.
- Seeds val 0.485 / 0.493 / 0.488 (best so far). Validation (progression, consensus): gcev3 47.5 -> gcev5 48.7.
- Test, once (gcev3 vs gcev5, progression): consensus 53.2 -> 50.2, old 53.0 -> 50.7, v3 46.1 -> 44.0.
  McNemar on consensus: 428 beats fixed vs 774 broken, p = 2e-23; 12 of 29 test songs better, 16 worse.
- Validation (14 songs, 3 reciters) and test (29 songs, 6 reciters) disagree; the test is larger and decides.
  Not a reciter imbalance (largest reciter 8% of v5 vs 9% of v3). Most likely the later songs (large archive
  channels) carry noisier labels that pass the 0.68 fit threshold. gcev3 (723 songs) stays the "New model".
- Data-size curve on test (consensus, progression): 102 songs 48.9, 230 48.6, 723 53.2, 2,034 50.2.

### Stricter label filters on the 2,034 songs - final answer at the time: gcev3 stays (superseded by the cross-validation below)
- New songs' chord fit is the same as v3's (median 0.75, quartiles 0.72/0.78): the fit value does not explain
  why gcev5 lost on test.
- Three filters, 3 seeds each (`data/split_v5{f72,f76,yes}.json`): fit >= 0.72 (1,587 songs), fit >= 0.76 (934),
  label "yes" only (1,052). Validation (progression, consensus): gcev3 47.5, gcev5 48.7, f72 47.6, f76 47.2,
  yes 49.3 -> "yes" chosen.
- Test, once (gcev3 vs gceyes, progression): consensus 53.2 vs 52.7 (McNemar 525 vs 581, p = 0.10), old labels
  53.0 vs 53.0 (p = 0.85), v3 labels 46.1 vs 45.4; 13 test songs better, 15 worse. No significant difference.
- Conclusion: past ~700 well-labelled songs, more data (or cleaner subsets of it) no longer raises accuracy;
  the limit is the input (one vocal histogram per beat) and label noise, not the amount of data.
  gcev3 (723 songs) stays the "New model". The test set has now been used for three comparisons today; it is
  not used again for this question.

### Bigger GRU on the 2,034 songs (widev5) - no gain
- Same data and recipe as gcev5, GRU 128 units x 3 layers (about 4-5x the parameters), 3 seeds.
- Seeds val 0.476 / 0.489 / 0.492, train accuracy 0.46-0.53 (the small model: 0.47-0.50).
- Validation (progression, consensus): gcev5 48.7, widev5 48.1 (per beat 49.8 vs 49.7). Not tested.
- Conclusion: more capacity does not fit the labels better or generalise better; the limit is the input and
  the label noise. gcev3 (723 songs, test 53.2%) stays the final model.

### Sub-beat and held-note vocal inputs (subv3) - no gain
- `src/subbeat_features.py`: from the stored pitch track, per beat 3 extra quarter-tone histograms: first half,
  second half, held notes (same bin >= 0.25 s). Input 98 = 4 x 24 (rotated together, key-equivariant) + 2.
  The halves agree with the full-beat argmax on 75% of beats; 55% of beats contain a held note.
- Same 723 songs, recipe and 3 seeds as gcev3 (`night.py gce+sub`); about 131k parameters (126k before).
- Seeds val 0.471 / 0.474 / 0.474. Validation (progression, consensus): gcev3 47.5, subv3 47.0;
  per beat 48.8 vs 47.8. Not tested.
- Conclusion: timing inside the beat and held notes add no information the model can use for the chord.

### How we count a chord as correct (`src/acceptable.py`, `outputs/acceptable.json`)
- A sung note fits several chords (E fits C, Am, Em), so exact match against one automatic label undercounts.
  Final model (gcev3) scored with more lenient rules; every rule also applied to baselines (random = expected
  value over the 24 chords; tonic / local melody = no-learning baselines; majority* uses the answers).
  Rules fixed on validation; test run once, for measurement only (no model choice made from it).
- Rules: exact; root (quality ignored); any label set agrees; near = shares 2 of 3 notes with the label
  (C <-> Am, Em, Cm); near+mel ("acceptable") = exact, or near AND contains the beat's most-sung note;
  top-2 / top-3 = label among the model's best 2 / 3 chords (per beat).
- Test, consensus beats (29 songs, 11,609 beats), model + progression vs best no-learning baseline (tonic):

  | rule | model | tonic | random | majority* |
  |---|---|---|---|---|
  | exact | 53.2 | 22.8 | 4.2 | 45.5 |
  | root | 55.1 | 32.7 | 8.3 | 47.1 |
  | near | 75.0 | 49.7 | 16.7 | 64.3 |
  | near+mel (acceptable) | 67.1 | 37.0 | 10.1 | 57.0 |
  | top-2 / top-3 (per beat) | 72.4 / 84.1 | | 8.3 / 12.5 | |

  Validation, same rules: exact 47.5, near 67.0, acceptable 60.2, top-3 78.6.
- Only 62% of label chords contain the beat's most-sung note (60% on validation): the voice often sings
  passing / quarter-tone notes, so "contains the melody note" alone cannot define correctness (a first
  version of near+mel without "exact OR" scored below exact match for that reason).
- Wrong root with right quality is rare (root 55.1 vs exact 53.2): errors are mostly a different chord,
  and about half of them (75.0 - 53.2 = 22 points) are a close neighbour of the label.
- The model's lead over the best baseline stays about 30 points under every rule, so the lenient numbers
  are not just leniency. Per beat scores 1-2 points above the progression model under every rule here
  (as on validation); the plugin keeps the progression model for steadier chords.
- Suggested report wording: exact 53.2%; acceptable (exact or a close chord containing the sung note) 67.1%;
  the right chord is among the plugin's top 3 suggestions 84.1% of the time.

### Cross-validation by reciter, 723-song set (`src/make_cv.py`, `src/run_cv.sh`, `src/cv_eval.py`)
- Why: the fixed test set is 29 songs / 6 reciters (95% range about 47-60%), and validation is 14 songs /
  2 reciters (about +-10 points), too small to rank models that differ by 1 point.
- Folds: the 766 songs of split_v3 (train + val + test), 41 reciters dealt into 5 folds of ~153 songs
  (largest reciter first, into the smallest fold). Per fold: test = its reciters, val = whole reciters from
  the other folds (39-52 songs; early stopping, major offset, progression lambda), train = the rest
  (561-574 songs). Same recipe as gcev3 (gce, 3 seeds per fold, `night.py`).
- Training: 15 runs, 8-25 min each on the MacBook. Seed val per fold: f0 0.49-0.50, f1 0.38-0.40,
  f2 0.43-0.45, f3 0.42 (stopped after 7-9 epochs, train 0.39), f4 0.42-0.44.
- Scoring: consensus labels exist only for the first 145 songs, so all songs are scored on our own labels
  (on those 145 songs: consensus 46.0% vs ours 46.4%, so the yardstick barely matters).
- Results (model + progression, all 759 songs with labelled beats): exact 41.2% (95% by songs 39.5-42.8,
  by reciters 37.9-43.9), root 43.6, near 63.6, acceptable 55.8; per beat: exact 41.9, top-2 59.4,
  top-3 69.7. Baselines: tonic 17.5 / local melody 18.6 exact, 27.7 / 31.5 acceptable.
- The original 29 test songs under cross-validation: 51.3% (gcev3, trained on all 723: 53.0%, same labels).
  The drop from ~51 to ~41 is the songs, not the yardstick: the newer songs and reciters are harder or
  have noisier labels.
- Per reciter (exact): 9-87%; small reciters vary most. Hussein Al-Abadi (19 songs, 8.9%) is an outlier
  worth a listen (labels or tuning).
- Next: the same folds with the 2,034-song training set (below).

### Cross-validation by reciter, 2,034-song training set (`src/run_cv_pool.py`, `src/cv_compare.py`)
- Folds `data/cv/fold<k>_v5.json`: identical val and test songs to the 723-song folds; train = every song of
  split_v5 whose reciter is not in that fold's val or test (1,461-1,643 songs). Same recipe, 3 seeds per fold.
- Training: 15 runs on the Mac Studio (M2 Ultra, 12 at a time x 2 threads, run from the SSD), 55 min-1h46 each,
  about 2 h 15 min in all. Seed val per fold (723 -> 2,034): f0 0.49 -> 0.51, f1 0.39 -> 0.41, f2 0.44 -> 0.44,
  f3 0.42 -> 0.45, f4 0.43 -> 0.46. Fold 3 no longer stops early (14-16 epochs).
- Results (model + progression, all 759 songs, our labels): exact 44.0% (95% by songs 42.4-45.6, by reciters
  41.1-46.3), root 46.2, near 65.6, acceptable 58.0; per beat: exact 44.8, top-2 64.0, top-3 76.6.
  Consensus labels (145 songs): exact 48.1% (was 46.0).
- Paired with the 723-song run on the same songs (`outputs/cv723_vs_cv2034.json`): exact +2.8 (95% by songs
  +2.1 to +3.7, by reciters +1.8 to +4.1), root +2.6, near +1.9, acceptable +2.2; 445 songs better, 230 worse,
  84 equal; 35 of 41 reciters better (largest: Mohammad Al-Hojairat +16.5, Ali Saeed Al-Waeli +15.4).
- The original 29 test songs: 51.3% -> 51.6%. The earlier decision ("gcev3 stays", from those 29 songs) is
  overturned: on 759 songs and 41 reciters, more data clearly helps. The 6 original test reciters happen to be
  ones that do not gain.
- Hussein Al-Abadi stays the worst (8.9% -> 6.3%): a label or tuning problem, not lack of data.
- Decision: the plugin now uses gcev5 (trained on all 2,034 songs, `src/export_gcev5.py`: major offset 1.0 by
  validation macro F1, transitions fit on the split_v5 training songs). Its "Previous model" switch gives gcev3.

### 36-chord model (major, minor, sus) - trained and scored: no gain, sus is not predictable from the voice
- Code by the teammate (`src/train_sus.py`): sus2/sus4 merged into one sus class per root, power chords kept
  root-only; each network starts from the matching 24-chord network. Trained on the MacBook: 18 networks
  (5 folds x 3 seeds + 3 for the plugin), 4-12 epochs each, 103 min with 5 at a time.
- Cross-validation, same 766 test songs, 3-seed ensembles, offset and progression weight chosen on validation
  (`outputs/sus_eval.json`): major/minor beats 43.9% (24 chords) vs 43.7% (36 chords), all beats 40.5 vs 40.3,
  close 64.0 vs 63.8 (differences -0.2, 95% by reciters about -0.4 to +0.1).
- The 36-chord model says sus on 11 of 297,109 beats; recall on the 23,040 sus beats is 0%. The network pushes
  P(sus) to about 0.001 during training.
- Threshold or signal? (`src/sus_offset_check.py`): P(sus) separates sus beats from the others only weakly
  (AUC 0.56-0.69 across folds); a sus bonus of up to +4 (x55) chosen against validation gives 1-17% precision,
  at most 1.3% recall and no better scores. The singer's line hardly tells whether the producer played a sus
  chord: with no third sung, major, minor and sus all fit, and the choice is the producer's.
- Decision: the plugin keeps the 24-chord model. Sus is better offered as a voicing choice (play the chord
  without its third) than predicted.

### Neutral thirds in the voice over "no-third" labels (`src/neutral_third_vocal.py`)
- Question: the labeller folds the pads to 12 notes, so a pad chord with a neutral third (C - E half-flat - G)
  may come out as sus or power chord. Then the singer should sing the neutral third more often on those beats.
- 2,077 usable songs, confident labelled beats; vocal 24-bin histogram at the minor, neutral and major third of
  the labelled root (`outputs/neutral_third_vocal.json`). When a third is sung, it is the neutral one on
  8.4% of major and 9.5% of minor beats, but 21.4% of sus2, 27.2% of sus4 and 26.2% of power-chord beats.
- So neutral thirds and "no-third" labels go together (2.5-3x), but only on about 8-11% of sus beats is there
  such a sign in the voice (a third is sung on 31-43% of them): it does not rescue the 36-chord model.
- Open: on those beats, do the pads play no third (labels right; arrangers avoid the clash -> a "no-third
  voicing" rule in the plugin) or a neutral third (labels wrong -> a neutral chord class)? Needs the pads
  analysed in 24 bins (quarter tones) instead of 12.
