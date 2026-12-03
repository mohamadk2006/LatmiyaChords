# Standalone demo: vocal in, chords out

The plugin needs macOS and Cubase. `src/demo.py` runs the same analysis and model on any computer, from the
command line: give it a vocal recording, get one chord per bar, 2 alternatives per bar, the bars to check first,
and a MIDI file. It calls the plugin's own analysis code (`src/plugin_helper.py`: pYIN pitch histogram per beat,
gcev5 3-GRU ensemble, major offset, chord moves) and decodes bars as the plugin does (`plugin/Source/ChordModel.cpp`).

## Try it (about 1 minute, no data drive needed)
```bash
pip install -r requirements.txt
python src/demo.py demo/example_vocal.wav --bpm 90 --midi chords.mid
```
`demo/example_vocal.wav` is a synthetic "sung" line (`demo/make_example.py`, no copyrighted audio) over a known
progression, `demo/example_chords.json`. Expected result, saved in `demo/example_result.json`:

| bar | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| true chord | Am | Am | Dm | Dm | G | G | C | C | F | F | E | E | Am | Am | E | Am |
| demo | Am | C | F | F | G | G | G | C | F | F | E | E | E | Am | E | E |

10 of 16 bars exact, and on all 16 the true chord is the demo's chord or one of its 2 alternatives (each miss has
it as the first alternative). Bars 3 and 4 (wrong) are among the 3 flagged "check".

## Your own vocal
```bash
python src/demo.py my_vocal.wav --bpm 92 --first-beat 0.35 --out result.json --midi chords.mid --csv chords.csv
python src/demo.py my_vocal.wav --beat-times beats.txt     # a song that drifts in tempo: one beat time per line
```
- Use a vocal-only track (separated with Demucs, as the training data was), not the full mix.
- Give the tempo (`--bpm`, and `--first-beat`: the time in seconds of a bar's first beat) or the beat times, as the
  plugin takes them from Cubase. Without them the demo estimates the tempo, but on 5 real vocals that estimate
  was 1.4-2.1 times the true tempo, so the result would be wrong; the demo says so when it estimates.
- On Windows, run with `PYTHONUTF8=1` if the file name is not in English.

## Chord sheet (`--csv`)
A table to open in Excel or send to someone without a DAW: one row per bar with its start time, the chord, the 2
alternatives, and `CHECK` on the bars the model is least sure of (`--flags`, 10 by default). The example vocal's
sheet is `demo/example_sheet.csv`:

| bar | start | chord | alternatives | status |
|---|---|---|---|---|
| 1 | 0:00.00 | Am | C, F | CHECK |
| 2 | 0:02.67 | C | Am, F | CHECK |
| 3 | 0:05.33 | F | Dm, Am | CHECK |
| ... | | | | |
| 16 | 0:40.00 | E | Am, F | CHECK |

On this example all 6 wrong bars (2, 3, 4, 7, 13, 16) are among the 10 marked `CHECK`, and each has the right
chord as its first alternative.

## How well it works end to end (real vocals)
`demo/check_real_vocals.py` runs the demo on 5 real vocals (one per reciter, round-1 test songs of the reciter
cross-validation), with round 1's networks, which never heard these reciters, and scores it against our labels
(`demo/real_vocals_check.json`; the audio is not in the repository):

| reciter | demo (end to end) | cross-validation, same song |
|---|---|---|
| Mohammed Bojbara | 30.9% | 33.7% |
| Ahmed Al-Saadi | 45.7% | 42.0% |
| Hadi Habs | 71.1% | 73.3% |
| Ammar Al-Kinani | 32.2% | 36.7% |
| Mulla Ali Al-Waeli | 79.7% | 79.9% |
| all 5 | **48.4%** | **50.6%** |

The demo recovers the evaluated result within about 2 points. The remaining gap is expected: the demo works like
the plugin (progression weight 0.25 so its change-rate slider does something, which cost about 0.9 point on
validation; plain 4-beat bars) where the cross-validation used weight 0 and each song's measured bar lines.
Each 3-5 minute song took 30-80 s on a laptop CPU.

## Reliability tests
```bash
python -m unittest tests.test_demo -v      # 13 cases, under 1 minute after the first run
```
Results with expected and observed behaviour: `outputs/reliability_tests.json`.

| input | expected | observed |
|---|---|---|
| example vocal, known chords | runs, half or more exact, MIDI written | 10/16 exact, 16/16 among the 3 shown, 48 MIDI notes |
| example vocal, chord sheet (`--csv`) | one row per bar, same chords, bars every 2.67 s, CHECK marks | 16 rows, as expected |
| same file again | identical answer to the saved one | identical |
| wrong tempo (45 instead of 90 bpm) | runs, chords blur | runs, 8 double-length bars, 5/8 match |
| 20 s of silence | refuse: no singing | refused (exit 2) |
| 20 s of white noise | refuse: no singing | **at first: gave chords.** Fixed: refused (exit 2) |
| 2 s recording | refuse: too short | refused (exit 2) |
| missing file, folder, .txt, empty .wav, corrupt .wav | one-line error | one-line error, exit 2, no crash |
| tempo 500 bpm, beat-times file with text | one-line error | one-line error, exit 2 |

The noise case is the one failure the tests found. The pitch tracker "hears" a voice in white noise (on about 40%
of beats) but with no clear note: the largest share of one pitch bin per sung beat ("pitch focus") is 0.30 for
noise and 0.449 to 0.70 for the 2,077 real songs. The demo now refuses below 0.4, which refuses none of the real
songs.
