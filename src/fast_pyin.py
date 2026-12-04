"""Faster pYIN for the plugin, API and command-line demo: same algorithm and results as librosa.pyin.

librosa 1.0.1 runs one step of pYIN (turning each frame's YIN curve into pitch candidates) as a Python loop over
frames, with a scipy distribution call per frame: on a 5-minute vocal that loop alone takes about 20 s. Here the
same per-frame computation is compiled with numba. Everything else (framing, the YIN curves, the pitch-tracking
Viterbi) is still librosa's own code, which calls this function in place of its private helper.

Checked against librosa.pyin in tests/test_web.py (FastPyinTests): the same pitch track and voicing decisions and
the same chords on the example. Used only for the pinned librosa version; any other version runs librosa unchanged.

Usage:  import fast_pyin; f0, voiced_flag, voiced_prob = fast_pyin.pyin(y, sr=..., ...)   (same arguments)
"""
import librosa
import librosa.core.pitch as _pitch
import numba
import numpy as np

SUPPORTED = librosa.__version__ == "1.0.1"     # the helper below mirrors this version's private code


@numba.njit(cache=True)
def _trough_probs(yin_frames, yin_probs, thresholds, lam, beta_probs, no_trough_prob):
    """yin_probs[p, i]: probability that period p is the pitch of frame i (librosa's per-frame loop, compiled)."""
    n_per, n_frames = yin_frames.shape
    k = thresholds.shape[0] - 1                 # thresholds[1:]
    troughs = np.empty(n_per, np.int64)
    probs = np.empty(n_per, np.float64)
    fact_num = 1.0 - np.exp(-lam)
    for i in range(n_frames):
        y = yin_frames[:, i]
        n = 0                                   # local minima: y[p] < y[p-1] and y[p] <= y[p+1]; ends as librosa
        if y[0] < y[1]:
            troughs[n] = 0
            n += 1
        for p in range(1, n_per - 1):
            if y[p] < y[p - 1] and y[p] <= y[p + 1]:
                troughs[n] = p
                n += 1
        if y[n_per - 1] < y[n_per - 2]:
            troughs[n] = n_per - 1
            n += 1
        if n == 0:
            continue
        for t in range(n):
            probs[t] = 0.0
        for j in range(k):                      # Boltzmann prior over the troughs below each threshold
            thr = thresholds[j + 1]
            cnt = 0
            for t in range(n):
                if y[troughs[t]] < thr:
                    cnt += 1
            if cnt == 0:
                continue
            fact = fact_num / (1.0 - np.exp(-lam * cnt))
            pos = 0
            for t in range(n):
                if y[troughs[t]] < thr:
                    probs[t] += fact * np.exp(-lam * pos) * beta_probs[j]
                    pos += 1
        g = 0                                   # global minimum (first one), as np.argmin
        for t in range(1, n):
            if y[troughs[t]] < y[troughs[g]]:
                g = t
        below = 0                               # thresholds not above the global minimum
        for j in range(k):
            if not (y[troughs[g]] < thresholds[j + 1]):
                below += 1
        extra = 0.0
        for j in range(below):
            extra += beta_probs[j]
        probs[g] += no_trough_prob * extra
        for t in range(n):
            yin_probs[troughs[t], i] = probs[t]


def _helper(yin_frames, sr, thresholds, boltzmann_parameter, beta_probs, no_trough_prob, min_period, fmin,
            n_pitch_bins, n_bins_per_semitone):
    """Drop-in for librosa.core.pitch.__pyin_helper (librosa 1.0.1): same inputs, same outputs."""
    yin_probs = np.zeros_like(yin_frames)
    _trough_probs(np.ascontiguousarray(yin_frames), yin_probs, np.asarray(thresholds, np.float64),
                  float(boltzmann_parameter), np.asarray(beta_probs, np.float64), float(no_trough_prob))

    # From here on: librosa's own code, unchanged.
    yin_period, frame_index = np.nonzero(yin_probs)
    n_periods = yin_frames.shape[0]
    interior = (yin_period > 0) & (yin_period < n_periods - 1)
    p_safe = np.clip(yin_period, 1, n_periods - 2)
    v_center = yin_frames[p_safe, frame_index]
    v_plus = yin_frames[p_safe + 1, frame_index]
    v_minus = yin_frames[p_safe - 1, frame_index]
    a = v_plus + v_minus - 2.0 * v_center
    b = 0.5 * (v_plus - v_minus)
    valid = interior & (np.abs(b) < np.abs(a))
    shift = np.zeros_like(b)
    np.divide(-b, a, out=shift, where=valid)
    period_candidates = min_period + yin_period + shift
    f0_candidates = sr / period_candidates
    bin_index = 12 * n_bins_per_semitone * np.log2(f0_candidates / fmin)
    bin_index = np.clip(np.round(bin_index), 0, n_pitch_bins).astype(int)
    observation_probs = np.zeros((2 * n_pitch_bins, yin_frames.shape[1]))
    observation_probs[bin_index, frame_index] = yin_probs[yin_period, frame_index]
    voiced_prob = np.clip(np.sum(observation_probs[:n_pitch_bins, :], axis=0, keepdims=True), 0, 1)
    observation_probs[n_pitch_bins:, :] = (1 - voiced_prob) / n_pitch_bins
    return observation_probs[np.newaxis], voiced_prob


def pyin(y, **kw):
    """librosa.pyin with the per-frame loop compiled; falls back to librosa itself on other librosa versions."""
    if not SUPPORTED:
        return librosa.pyin(y, **kw)
    name = "__pyin_helper"                      # librosa's pyin looks this module-level name up at call time
    original = getattr(_pitch, name)
    setattr(_pitch, name, _helper)
    try:
        return librosa.pyin(y, **kw)
    finally:
        setattr(_pitch, name, original)
