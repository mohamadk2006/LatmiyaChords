"""Quick diagnostic for a candidate dataset track.

Reports: duration, harmonic/percussive balance, vocal pitch (pYIN) stats,
24-bin (quarter-tone) pitch-class histogram relative to an estimated tonic,
and how "chordal" the accompaniment is (chroma stability / number of active
pitch classes). Saves a figure next to the audio file.

Usage: python src/analyze_track.py data/raw/<file> [--seconds N]
(figure is saved to outputs/figures/)
"""
import argparse
from pathlib import Path

import librosa
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

QT_NAMES = ["C", "C+", "C#", "C#+", "D", "D+", "Eb", "Eb+", "E", "E+", "F", "F+",
            "F#", "F#+", "G", "G+", "Ab", "Ab+", "A", "A+", "Bb", "Bb+", "B", "B+"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--seconds", type=float, default=None, help="analyze only the first N seconds")
    args = ap.parse_args()

    path = Path(args.audio)
    y, sr = librosa.load(path, sr=22050, mono=True, duration=args.seconds)
    dur = len(y) / sr
    print(f"File: {path.name}\nDuration analysed: {dur/60:.1f} min")

    # --- Harmonic vs percussive energy ---
    y_h, y_p = librosa.effects.hpss(y)
    e_h, e_p = np.sum(y_h**2), np.sum(y_p**2)
    print(f"Harmonic energy share: {e_h/(e_h+e_p):.0%}  | percussive: {e_p/(e_h+e_p):.0%}")

    tempo, beats = librosa.beat.beat_track(y=y_p, sr=sr)
    print(f"Estimated tempo: {float(np.atleast_1d(tempo)[0]):.0f} BPM, {len(beats)} beats")

    # --- Vocal pitch via pYIN (on harmonic part) ---
    hop = 512
    f0, voiced, _ = librosa.pyin(y_h, fmin=70, fmax=900, sr=sr, hop_length=hop, frame_length=2048)
    f0v = f0[voiced & ~np.isnan(f0)]
    print(f"Voiced frames: {voiced.mean():.0%}")
    if len(f0v):
        print(f"Pitch range: {librosa.hz_to_note(np.percentile(f0v,5))} – {librosa.hz_to_note(np.percentile(f0v,95))}"
              f" (median {librosa.hz_to_note(np.median(f0v))})")

    # --- Quarter-tone pitch-class histogram ---
    midi = librosa.hz_to_midi(f0v)
    qt = np.round(midi * 2).astype(int) % 24
    hist = np.bincount(qt, minlength=24).astype(float)
    hist /= hist.sum() or 1
    # Fraction of pitch mass sitting on quarter-tone (odd) bins, after
    # re-centering so the strongest bin is on the 12-TET grid.
    tonic_bin = int(np.argmax(hist))
    shifted = np.roll(hist, -tonic_bin)
    qt_share = shifted[1::2].sum()
    # Fine deviation from 12-TET in cents (relative to the tonic offset)
    cents = (midi - (tonic_bin / 2.0)) * 100 % 100
    cents = np.where(cents > 50, cents - 100, cents)
    near_quarter = np.mean(np.abs(np.abs(cents) - 50) < 15)
    print(f"Most frequent pitch class (tonic guess): {QT_NAMES[tonic_bin]}")
    print(f"Pitch mass on quarter-tone bins: {qt_share:.0%}  | frames ~50 cents off 12-TET grid: {near_quarter:.0%}")
    top = np.argsort(hist)[::-1][:8]
    print("Top pitch classes:", ", ".join(f"{QT_NAMES[i]} {hist[i]:.0%}" for i in top))

    # --- Accompaniment chordality: chroma on harmonic part, excluding melody note ---
    chroma = librosa.feature.chroma_cqt(y=y_h, sr=sr, hop_length=hop)
    beat_chroma = librosa.util.sync(chroma, beats, aggregate=np.median) if len(beats) > 2 else chroma
    active = (beat_chroma / (beat_chroma.max(axis=0, keepdims=True) + 1e-9) > 0.6).sum(axis=0)
    print(f"Avg active pitch classes per beat: {active.mean():.1f} (1-2 ≈ melody/drone only, 3+ ≈ chords)")
    # Chroma change between beats: chord progressions produce periodic large changes
    change = np.linalg.norm(np.diff(beat_chroma, axis=1), axis=0)
    print(f"Mean beat-to-beat chroma change: {change.mean():.2f}")
    # Drone check: is one pitch class present in >80% of beats?
    presence = (beat_chroma / (beat_chroma.max(axis=0, keepdims=True) + 1e-9) > 0.5).mean(axis=1)
    pcs = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    print("PC presence across beats:", ", ".join(f"{pcs[i]} {presence[i]:.0%}" for i in np.argsort(presence)[::-1][:5]))

    # --- Figure ---
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    t = librosa.times_like(f0, sr=sr, hop_length=hop)
    axes[0].plot(t, librosa.hz_to_midi(f0), lw=0.6)
    axes[0].set(title="Vocal f0 (pYIN, MIDI)", xlabel="s", ylabel="MIDI")
    axes[1].bar(range(24), hist, color=["C0" if i % 2 == 0 else "C3" for i in range(24)])
    axes[1].set_xticks(range(24), QT_NAMES, rotation=60)
    axes[1].set(title="Quarter-tone pitch-class histogram (red = quarter-tone bins)")
    librosa.display.specshow(beat_chroma, y_axis="chroma", ax=axes[2])
    axes[2].set(title="Beat-synchronous chroma (harmonic component)")
    fig.tight_layout()
    fig_dir = Path(__file__).resolve().parent.parent / "outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / (path.stem + "_analysis.png")
    fig.savefig(out, dpi=110)
    print(f"Figure saved: {out}")


if __name__ == "__main__":
    import librosa.display  # noqa: F401
    main()
