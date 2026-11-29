"""MERT-v1-95M embeddings of the Demucs vocal stem, pooled per beat (same beats as the labels).
MERT (Li et al. 2023, self-supervised music model, 24 kHz, 75 frames/s, 12 transformer layers).
Audio in 20 s windows with 15 s hop (2.5 s context kept on each side), frames averaged per beat.
Saved: data/mert/<track>.npz with layers 4, 6, 8, 12 as (beats, 768) float16.
Also the 12 synthetic-benchmark excerpts with and without pad bleed (data/mert_synth/{bleed,clean}),
for the leakage test (src/bleed_test.py protocol).
Usage: python src/mert_features.py [real|synth]
"""
import csv, json, sys, unicodedata
from pathlib import Path
import librosa
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_chords as T

LAYERS = (4, 6, 8, 12)
SR, FPS, WIN, HOP = 24000, 75, 20.0, 15.0
nf = lambda s: unicodedata.normalize("NFC", s)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_model():
    from transformers import AutoModel
    m = AutoModel.from_pretrained(str(T.ROOT / "ext/mert/MERT-v1-95M"), trust_remote_code=True, local_files_only=True)
    return m.eval().to(dev)


def frames(model, y):
    """(layers, frames, 768) for the whole signal."""
    n = int(np.ceil(len(y) / SR * FPS))
    out = np.zeros((len(LAYERS), n, 768), np.float32)
    marg = (WIN - HOP) / 2
    s = 0.0
    while s * SR < len(y):
        a = max(0.0, s - marg); b = s + HOP + marg
        seg = y[int(a * SR):int(b * SR)]
        if len(seg) < SR // 2:
            seg = np.pad(seg, (0, SR // 2 - len(seg)))
        seg = (seg - seg.mean()) / (seg.std() + 1e-7)          # Wav2Vec2FeatureExtractor do_normalize
        with torch.no_grad():
            hs = model(torch.from_numpy(seg.astype(np.float32))[None].to(dev), output_hidden_states=True).hidden_states
        H = torch.stack([hs[l][0] for l in LAYERS]).float().cpu().numpy()
        f0 = int(round((s - a) * FPS)); k = int(round(HOP * FPS))
        dst = int(round(s * FPS))
        take = H[:, f0:f0 + k]
        m = min(take.shape[1], n - dst)
        if m > 0:
            out[:, dst:dst + m] = take[:, :m]
        s += HOP
    return out


def pool(F, bt, end):
    ends = np.append(bt[1:], end)
    res = np.zeros((F.shape[0], len(bt), 768), np.float16)
    for i, (a, b) in enumerate(zip(bt, ends)):
        i0, i1 = int(a * FPS), max(int(a * FPS) + 1, int(b * FPS))
        i1 = min(i1, F.shape[1])
        if i0 < i1:
            res[:, i] = F[:, i0:i1].mean(1)
    return res


def run(model, wav, bt, out):
    y = librosa.load(wav, sr=SR)[0]
    P = pool(frames(model, y), bt, len(y) / SR)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{f"l{l}": P[i] for i, l in enumerate(LAYERS)})


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "real"
    model = load_model()
    if mode == "real":
        split = json.loads((T.ROOT / "data" / "split.json").read_text())
        names = [t["track"] for v in split.values() for t in v]
        stems = {nf(p.name): p for p in (T.ROOT / "data" / "stems" / "htdemucs").iterdir()}
        labs = {nf(p.stem): p for p in T.LABELS.glob("*.csv")}
        for i, nm in enumerate(names):
            out = T.ROOT / "data" / "mert" / f"{nm}.npz"
            if out.exists():
                continue
            bt = np.array([float(r["time"]) for r in csv.DictReader(labs[nf(nm)].open(encoding="utf-8"))])
            run(model, stems[nf(nm)] / "vocals.mp3", bt, out)
            print(i + 1, len(names), nm[:40], flush=True)
    else:
        import bleed_test as BT
        items = json.loads((BT.DIR / "truth.json").read_text())
        for it in items:
            bt = BT.beat_times(it)
            run(model, BT.DIR / "stems" / "htdemucs" / it["name"] / "vocals.wav", bt, T.ROOT / "data" / "mert_synth" / "bleed" / f"{it['name']}.npz")
            run(model, BT.clean_stem(it), bt, T.ROOT / "data" / "mert_synth" / "clean" / f"{it['name']}.npz")
            print(it["name"], flush=True)
    print("MERT_DONE", mode)


if __name__ == "__main__":
    main()
