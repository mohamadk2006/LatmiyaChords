# Setup for a new machine

What you need: this repository (GitHub) and the external drive. Nothing else.

| What | Where |
|---|---|
| Code, splits, cross-validation folds, song survey (`data/dataset.csv`), final models, results, reports | this repository |
| Songs (`raw/`) and Demucs stems (`stems/htdemucs/<song>/vocals, other, bass, drums .mp3`) | drive, `LatmiyaChords/` |
| Beat times, chord labels, label scores, vocal features, bar grid | drive, `LatmiyaChords/project_data/` |

**The drive holds the only copy of the audio and stems.** Only read from it; write your outputs inside the repository.

## 1. Get the code
```bash
git clone git@github.com:mohamadk2006/LatmiyaChords.git
cd LatmiyaChords
```

## 2. Python environment (Python 3.12 or newer)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
On Windows use `.venv\Scripts\pip` and `.venv\Scripts\python`.

## 3. Link the drive into `data/`
Plug in the drive, then (replace the path with where the drive is mounted):
```bash
.venv/bin/python src/link_data.py "/Volumes/<drive name>/LatmiyaChords"
```
It should end with about `OK: 7376 songs with stems, 7441 label files`. On Windows, symlinks need Developer Mode
(Settings > For developers) or an administrator terminal.

## 4. Check it works
```bash
.venv/bin/python src/label_chords.py "data/stems/htdemucs/<any song folder>"
```
prints a chord summary for that song from its pads and bass stems.

## Where things are
- `data/dataset.csv`: one row per song (7,442): reciter, tonic and scale hints, quarter-tone share of the vocal,
  stem levels, `pads_chord_fit`, `chord_labels_usable` (yes / maybe / no), tempo.
- `data/beats/<song>.json`: beat times (`beats`), tempo. `data/labels/<song>.csv`: one chord per beat
  (root, quality: maj, m, sus2, sus4, 5, N; confidence), from `src/label_chords.py`.
- `src/label_chords.py`: how the labels are made (12-bin chroma of the pads stem against chord templates, plus
  the bass note). `src/night.py`: the chord model. `src/cv_eval.py`: the evaluation.
- The README has the method, the results and the full lab log.

## Training the 36-chord model (major, minor, sus) - `src/train_sus.py`
Only training is needed: separation, beats, labels and vocal features are already on the drive and are not redone.
Each 36-chord network starts from the matching 24-chord network and learns the sus chords on top
(see the top of `src/train_sus.py`). 18 networks: 5 cross-validation folds x 3 seeds, plus 3 for the plugin.

1. Get the latest version of the branch, and link the drive (step 3 above). The 24-chord cross-validation
   networks must be in `models/exp/` (`night_cv2034_f<k>_s<seed>.pt`, on the drive under
   `LatmiyaChords/project/models/exp/`):
   ```bash
   git checkout sus-chords && git pull
   ln -s "/Volumes/<drive name>/LatmiyaChords/project/models/exp" models/exp
   ```
2. Quick check of the whole pipeline (about 5 minutes): trains all 6 jobs for 1 epoch on 5 songs each,
   saves them, evaluates. Everything goes to `models/exp_sus_smoke/` and `outputs/sus_eval_smoke.json`,
   never to the real names. Then delete them:
   ```bash
   .venv/bin/python src/train_sus.py all --smoke 5 --seeds 0 --max-epochs 1 --jobs 3
   rm -rf models/exp_sus_smoke outputs/sus_eval_smoke.json
   ```
   Expect 6 `DONE saved` lines, then two tables (24 vs 36 chords, and "sus chords"). Its numbers mean
   nothing (5 songs, 1 epoch). Tested on Windows on 2 Dec: about 5 minutes.
3. Everything (trains all 18, 6 at a time, prints a progress table every 30 s, then evaluates):
   ```bash
   .venv/bin/python src/train_sus.py all --jobs 6 --threads 2
   ```
   If it stops, run the same command again: finished networks are kept. Logs: `models/exp_sus/logs/`.
4. Push the trained networks first, so the training is never lost even if something goes wrong after it:
   ```bash
   git add models/exp_sus/*.pt models/sus_s*.pt
   git commit -m "36-chord model: trained networks"
   git push
   ```
5. Then the results: `outputs/sus_eval.json` (and the table printed at the end):
   ```bash
   git add outputs/sus_eval.json
   git commit -m "36-chord model: evaluation"
   git push
   ```
   If the evaluation failed, push the networks anyway (step 4): it can be rerun on another computer with
   `python src/train_sus.py eval`.
On Windows add `PYTHONUTF8=1` (song names are Arabic) and `LATMIYA_DRIVE=E:/LatmiyaChords` before the command;
`bars.json` is then read from the drive.

## Working on a task
Make a branch, commit there, and open a pull request:
```bash
git checkout -b <your-task>
git push -u origin <your-task>
```
