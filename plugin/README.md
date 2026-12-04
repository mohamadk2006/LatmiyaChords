# LatmiyaChords: VST3 plugin for Cubase (stage 1: capture; v2: tempo map, bass line)

Suggests one chord per bar for a vocal, with two alternatives per bar, and exports MIDI.
Uses the evaluated model (balanced GRU + progression model) through `src/plugin_helper.py`.

## Use in Cubase
1. Rescan plugins once (Studio > VST Plug-in Manager), then insert **LatmiyaChords** on the vocal track
   (Insert effect, EECE490 folder). Audio passes through unchanged.
2. Press **Capture**, then play the song in Cubase from the start of the vocal (ideally bar 1).
   The plugin records the vocal with Cubase's tempo track, time signature and bar grid (no beat
   tracking). Any tempo track works, including a drifting one: if the producer did not set the
   tempo, run Cubase's Tempo Detection first (on the beat or the full mix, not on the vocal).
   Stop playback (or press **Stop capture**) at the end. Moving the playhead ends the capture.
3. Press **Analyse** (about 5-10 s for a song).
4. The chord lane shows each bar: the chosen chord (orange = a chord change) and two alternatives.
   - click an alternative: choose it; the bar is locked (blue) and the other bars re-decode around it
   - click the chord itself: lock / unlock it; right-click: unlock
   - darker bars tagged "no voice": the singer sings in under 20% of the bar, so the model has
     little to go on there: check them by ear
   - orange chord name: the chord changes at this bar; blue: locked (fixed by you)
   - "check" tag: the 3 unlocked bars the model is least sure about; listening to these first fixes
     more bars per check than going left to right (simulated: 59.0% vs 56.8% of bars right after 20 checks)
   - **Undo** reverts the last lock / unlock
   - every click plays the chord (soft built-in pad + bass) so you can compare alternatives by ear
   - **Play along**: hear the chosen chords with the song while Cubase plays (silent during offline
     export by design; turn it off before a real-time export). If a click is silent while Cubase is
     stopped, Cubase may be suspending plug-ins on silent tracks: preview during playback instead.
   - slider: how readily chords change (middle = the setting chosen on the validation reciters)
5. **Drag chords** onto an instrument track (e.g. Nexus) and drop it at **bar 1**, or use
   **Save MIDI...** (chords). Voicing menu: **Triad** (3 notes, close), **Full** (low root + triad +
   octave on top, 5 notes), **Spread** (low root + fifth + open triad, 4-5 notes); **Smooth** picks
   the inversions that move least between chords (test song: top voices move ~4 semitones per change
   instead of 10-22). Voicing never changes which chord; it is saved with the project, and the click
   preview uses it. Full and Spread contain a low root (C2-B2): with the bass track you may prefer Triad.
   **Drag bass** gives a bass line on the chosen chords' roots (C2-B2), one note held for each chord;
   drop it on a bass instrument at bar 1.
   It follows your edits, so it never clashes with the chords you picked. In Cubase you can also turn the MIDI part into Chord Track events.
   Chords and edits are saved with the Cubase project.

Limits of this version: one time signature for the capture; chords change on Cubase's bar lines
(set bar 1 correctly in the project); 24 chords
(major/minor triads); needs this project folder and its `.venv` on the same Mac (the helper runs
locally; `install_mac.sh` sets both up). Use a clean vocal; a vocal separated from a full mix works too (Cubase 15 has stem separation).

## Install without building
`bash plugin/install_mac.sh` (from the repository folder): installs the ready-made build in `dist/` and links it
to this folder's Python environment. Test steps with a known answer: "Test it yourself" in the main README.

## Build
JUCE 9.0.6 in `plugin/JUCE` (`git clone --depth 1 --branch 9.0.6 https://github.com/juce-framework/JUCE.git JUCE`), then
```
cmake -B build -G Xcode -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64" -DCMAKE_OSX_DEPLOYMENT_TARGET=12.0
cmake --build build --config Release      # installs ~/Library/Audio/Plug-Ins/VST3/LatmiyaChords.vst3
```
Tests (no Cubase needed): configure with `-DLATMIYA_TESTS=ON`, then
`build/LatmiyaHostTest_artefacts/Release/LatmiyaHostTest <vocal> <bpm> <first bar in s> <out dir>`.
It loads the installed VST3 like a host (audio pass-through, editor, state), then runs a vocal through
capture -> analysis -> decoding -> MIDI with a simulated transport. Checked on a 12.8-minute test
track: full audio captured, C++ decoding identical to the Python decoder on 308/308 bars, chords 49.3%
vs 48.6% for the evaluated pipeline on the same track.
Tempo map (v2): on the test track with the most tempo drift (Muslim Al-Waeli, tracked beats 68-107 BPM),
the transport followed the song's own beats, as a good tempo detection would. Per-beat agreement with
the labels: tempo map 57.9-60.7% vs one constant tempo 55.4-56.5% over the 4 bar shifts; best shift
(+1 beat) 60.7%, equal to the evaluated pipeline (60.7%). Only 285 trusted beats on that track, so a
small sample: the gain is suggestive, not proven. Note: states saved by v1 are not restored by v2.

## Files
- `Source/PluginProcessor.*`: capture (audio thread -> background WAV writer), runs the helper
- `Source/ChordModel.*`: per-bar scores, Viterbi with locked bars, MIDI writer, project state
- `Source/PluginEditor.*`: buttons, slider, chord lane, MIDI drag
- `../src/plugin_helper.py`: pitch tracking + model, returns per-bar scores and the progression matrix

Changes after the user's test in Cubase: it worked; "bass on beats" sounded better than held
notes, so it is now the only bass mode; the bar-shift arrows were removed at the user's request (the
shift code stays internal and is still covered by the test; projects saved with a shift are put back
on Cubase's bar lines when reopened).
Later: the user asked for held bass after all ("on beats" was the wrong choice), so the bass
is now one held note per chord; voicing menu + smooth voice-leading added.
Later: "Apply to repeats" removed from the window at the user's request (the repeat search
and its measured 78% / 90% precision stay documented in src/repeats.py and the project README).
Later: the helper uses a new model (3 GRUs trained with a noise-robust loss): 50.4% vs 45.4%
exact on the test reciters. "check" tags added. Host test: MIDI tick rounding tolerated in the voicing
and bass checks (they failed when bar 1 is not at 0 s; the plugin output was right).
Later: the user heard less chord variety from the new model on their song. Added a "Chord
variety: few <-> many" slider (0-1, default 0.5, saved with the project; double-click resets): each bar's
score is lowered by variety x log(the song's mean chord probability), pushing bars away from the song's
dominant chords. Measured in src/variety.py (bar level, as the plugin decodes): 0 gives 4.1/4.6 distinct
chords per song (val/test), 0.5 gives 4.9/5.9 (labels: 5.8), 1.0 gives 12-13 (too many). Bar accuracy
at 0.5: val 47.2 vs 46.8%, test 48.8 vs 49.6%. Host test checks the default, the save/restore and that
1 gives more chords than 0 (6 / 7 / 18 on the test vocal); src/plugin_parity.py checks that the C++
decoding equals the Python one (309/309 bars).
Later: redesigned window (ui-ux-pro-max "dark audio", minimal / Swiss): ModernLook (flat buttons,
thin sliders, switch toggles), one solid action colour (green Capture; Chords / Bass drag buttons
outlined), indigo ring + padlock for locked bars, amber ring + CHECK for the 3 least-sure bars, repeated
chords muted, alternatives as chips with hover, tooltips, status footer. Header shows the song summary:
maqam + tonic (src/maqam.py, a rule of thumb labelled "estimate": tonic agrees with the confirmed tonic
on 19/32 songs, maqam with the hand notes on 6/10; most misses read Bayati as Kurd), home chord, bars,
metre, tempo. Saved with the project. Host test checks the estimate exists and writes ui.png
(reports/plugin_ui.png). Parity still 309/309.

### Plugin switched to gcev5 (2,034 training songs)
Default model = `models/gcev5_s*.pt` (major offset 1.0 chosen on validation, `models/progression_v5.json` fit on
the split_v5 training songs; `src/export_gcev5.py`). Reason: reciter cross-validation on 759 songs / 41 reciters
gives +2.8 points exact over the 723-song recipe (44.0% vs 41.2%), 35 of 41 reciters better
(`outputs/cv723_vs_cv2034.json`). Checked: HostTest passes end to end on 4 test songs; Python/C++ parity 81/81 bars; the helper reports
"gce x3, 2,034 songs (gcev5)".

### Model switch removed, ready-made build (submission)
The A/B listening switch (previous model gcev3) was removed from the window: the plugin always uses gcev5, the
model chosen by the reciter cross-validation. Projects saved with the switch on open on gcev5.
The plugin now finds this folder at run time (the `LATMIYA_PROJECT_DIR` environment variable, then
`~/Library/Application Support/LatmiyaChords/project_dir.txt` written by `install_mac.sh`, then the folder it was
built from), so the ready-made universal build in `dist/` (Apple silicon + Intel, macOS 12+, signed ad hoc) works
from any clone: `bash plugin/install_mac.sh`. The host test now skips "apply to repeats" when a recording has no
repeated bar (that button was removed from the window earlier) instead of failing. Checked on the example vocal:
END-TO-END TEST PASSED on Apple silicon, the plugin also loads under Intel (Rosetta), parity 17/17 bars; with the
config file pointing to another copy of the project, the helper ran from that copy.
