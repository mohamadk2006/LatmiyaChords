#include "ChordModel.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace
{
    template <size_t N> std::array<float, N> floats (const juce::var& row)
    {
        std::array<float, N> a {};
        for (int i = 0; i < (int) N; ++i) a[(size_t) i] = (float) (double) row[i];
        return a;
    }
}

juce::String ChordModel::loadResult (const juce::var& json)
{
    if (! json.isObject())
        return "Analysis returned no result";
    if (json.hasProperty ("error"))
        return json["error"].toString();
    if (! json["beats"].isArray() || ! json["logp"].isArray() || ! json["transition"].isArray())
        return "Analysis result is malformed (old helper version?)";

    ChordModel m;
    for (auto& n : *json["names"].getArray()) m.names.add (n.toString());
    for (auto& b : *json["beats"].getArray())
    {
        m.beatPpq.push_back ((double) b["ppq"]);
        m.beatVoiced.push_back ((float) (double) b["voiced"]);
    }
    for (auto& row : *json["logp"].getArray()) m.beatLogp.push_back (floats<24> (row));
    if (json["hist"].isArray())
        for (auto& row : *json["hist"].getArray()) m.beatHist.push_back (floats<24> (row));
    if (json["repeats"].isObject())
    {
        m.repWindow = (int) json["repeats"]["window_bars"];
        m.repThreshold = (float) (double) json["repeats"]["threshold"];
        m.repGap = (int) json["repeats"]["min_gap_bars"];
    }
    auto* T = json["transition"].getArray();
    for (int a = 0; a < 24; ++a) m.transition[(size_t) a] = floats<24> ((*T)[a]);
    m.lambda = (float) (double) json["lambda"];
    if (json["maqam"].isObject())
    {
        m.maqamName = json["maqam"]["name"].toString(); m.tonicName = json["maqam"]["tonic"].toString();
        m.homeChord = json["maqam"]["home_chord"].toString(); m.maqamConf = (float) (double) json["maqam"]["confidence"];
    }
    m.num = (int) json["num"]; m.den = (int) json["den"];
    m.beatLen = (double) json["beat_len_ppq"];
    m.tempoMin = (double) json["tempo_min"]; m.tempoMax = (double) json["tempo_max"];

    if (m.names.size() != 24 || m.beatLogp.size() != m.beatPpq.size() || m.beatPpq.empty() || m.num < 1)
        return "Analysis result is malformed";
    m.rebuildBars();
    m.voicing = voicing; m.smooth = smooth;          // keep the user's voicing choice
    m.variety = variety;
    *this = std::move (m);
    decode (1.0f);
    return {};
}

void ChordModel::rebuildBars()
{
    bars.clear(); emission.clear();
    const int n = (int) beatPpq.size();
    songPrior.fill (0.0f);
    if (n > 0)
    {
        std::array<double, 24> mean {};
        for (auto& row : beatLogp)
            for (int c = 0; c < 24; ++c) mean[(size_t) c] += std::exp ((double) row[(size_t) c]) / (double) n;
        for (int c = 0; c < 24; ++c) songPrior[(size_t) c] = (float) std::log (mean[(size_t) c] + 1e-6);
    }
    std::vector<int> starts;
    if (shift > 0) starts.push_back (0);                         // the beats before the first shifted bar line
    for (int b = shift; b < n; b += num) starts.push_back (b);
    for (size_t i = 0; i < starts.size(); ++i)
    {
        const int a = starts[i], e = i + 1 < starts.size() ? starts[i + 1] : n;
        if (e <= a) continue;
        Bar bar { beatPpq[(size_t) a], beatPpq[(size_t) e - 1] + beatLen, 0.0, a, e - a };
        std::array<float, 24> em {};
        for (int k = a; k < e; ++k)
        {
            bar.voiced += (double) beatVoiced[(size_t) k] / (double) (e - a);
            for (int c = 0; c < 24; ++c) em[(size_t) c] += beatLogp[(size_t) k][(size_t) c] / (float) (e - a);
        }
        bars.push_back (bar);
        emission.push_back (em);
    }
    locked.assign (bars.size(), -1);
    path.assign (bars.size(), 0);

    // melody context per bar, as in src/repeats.py: bar mean histogram, centred by the track mean,
    // bars b-k..b+k concatenated (zeros beyond the ends), unit length
    barContext.clear();
    if (beatHist.size() != beatPpq.size()) return;
    const size_t nb = bars.size();
    std::vector<std::array<float, 24>> B (nb);
    std::array<float, 24> mean {};
    for (size_t b = 0; b < nb; ++b)
    {
        for (int k = 0; k < bars[b].numBeats; ++k)
            for (int c = 0; c < 24; ++c) B[b][(size_t) c] += beatHist[(size_t) (bars[b].firstBeat + k)][(size_t) c] / (float) bars[b].numBeats;
        for (int c = 0; c < 24; ++c) mean[(size_t) c] += B[b][(size_t) c] / (float) nb;
    }
    for (auto& row : B) for (int c = 0; c < 24; ++c) row[(size_t) c] -= mean[(size_t) c];
    for (size_t b = 0; b < nb; ++b)
    {
        std::vector<float> v;
        v.reserve ((size_t) (24 * (2 * repWindow + 1)));
        for (int d = -repWindow; d <= repWindow; ++d)
        {
            const long j = (long) b + d;
            for (int c = 0; c < 24; ++c) v.push_back (j >= 0 && j < (long) nb ? B[(size_t) j][(size_t) c] : 0.0f);
        }
        double norm = 0; for (float x : v) norm += (double) x * x;
        const float inv = (float) (1.0 / (std::sqrt (norm) + 1e-9));
        for (auto& x : v) x *= inv;
        barContext.push_back (std::move (v));
    }
}

std::vector<int> ChordModel::repeatsOf (int bar) const
{
    std::vector<std::pair<float, int>> found;
    if (barContext.size() != bars.size() || bar < 0 || bar >= (int) bars.size()) return {};
    const auto& a = barContext[(size_t) bar];
    for (int b = 0; b < (int) bars.size(); ++b)
    {
        if (std::abs (b - bar) < repGap) continue;
        float s = 0; const auto& v = barContext[(size_t) b];
        for (size_t i = 0; i < a.size(); ++i) s += a[i] * v[i];
        if (s >= repThreshold) found.push_back ({ s, b });
    }
    std::sort (found.begin(), found.end(), [] (auto& x, auto& y) { return x.first > y.first; });
    std::vector<int> out;
    for (auto& f : found) out.push_back (f.second);
    return out;
}

void ChordModel::setShift (int beats)
{
    shift = ((beats % num) + num) % num;
    rebuildBars();
}

void ChordModel::decode (float stability)
{
    const size_t n = bars.size();
    path.assign (n, 0);
    if (n == 0) return;
    const float lam = lambda * stability;
    const float NEG = -1.0e9f;
    auto em = [&] (size_t b, int c) { return locked[b] < 0 ? score (b, c) : (locked[b] == c ? 0.0f : NEG); };

    std::array<float, 24> D {};
    for (int c = 0; c < 24; ++c) D[(size_t) c] = em (0, c);
    std::vector<std::array<int, 24>> back (n);
    for (size_t b = 1; b < n; ++b)
    {
        std::array<float, 24> nd {};
        for (int c = 0; c < 24; ++c)
        {
            float best = -std::numeric_limits<float>::infinity(); int arg = 0;
            for (int p = 0; p < 24; ++p)
            {
                const float s = D[(size_t) p] + lam * transition[(size_t) p][(size_t) c];
                if (s > best) { best = s; arg = p; }
            }
            back[b][(size_t) c] = arg;
            nd[(size_t) c] = best + em (b, c);
        }
        D = nd;
    }
    int c = (int) (std::max_element (D.begin(), D.end()) - D.begin());
    for (size_t b = n; b-- > 0;)
    {
        path[b] = c;
        if (b > 0) c = back[b][(size_t) c];
    }
}

std::vector<int> ChordModel::checkFirst (int n) const
{
    std::vector<std::pair<float, int>> m;
    for (int b = 0; b < (int) bars.size(); ++b)
    {
        if (locked[(size_t) b] >= 0) continue;
        float a = -1.0e30f, c = -1.0e30f;                 // best and second best score
        for (int k = 0; k < 24; ++k)
        {
            const float e = score ((size_t) b, k);
            if (e > a) { c = a; a = e; }
            else if (e > c) c = e;
        }
        m.push_back ({ a - c, b });
    }
    std::sort (m.begin(), m.end());
    std::vector<int> out;
    for (size_t i = 0; i < m.size() && (int) i < n; ++i) out.push_back (m[i].second);
    return out;
}

int ChordModel::alternative (int bar, int k) const
{
    std::array<int, 24> order {};
    for (int c = 0; c < 24; ++c) order[(size_t) c] = c;
    const auto bi = (size_t) bar;
    std::sort (order.begin(), order.end(), [&] (int a, int b) { return score (bi, a) > score (bi, b); });
    int seen = 0;
    for (int c : order)
        if (c != path[(size_t) bar] && seen++ == k)
            return c;
    return order[0];
}

juce::String ChordModel::position (int bar) const
{
    const double barLen = beatLen * num, p = bars[(size_t) bar].startPpq;
    const int barNo = (int) std::floor (p / barLen + 1e-6) + 1;
    const int beatNo = (int) std::lround ((p - (barNo - 1) * barLen) / beatLen) + 1;
    return beatNo == 1 || beatNo > num ? juce::String (barNo) : juce::String (barNo) + "." + juce::String (beatNo);
}

std::vector<int> ChordModel::voice (int chord, int voicingType, const std::vector<int>* prevUpper, std::vector<int>* upperOut)
{
    const int r = chord / 2, third = chord % 2 ? 3 : 4;
    const int pcs[3] = { r % 12, (r + third) % 12, (r + 7) % 12 };
    const int lo = voicingType == triad ? 48 : 52;        // lowest upper note in [lo, lo + 11]
    // the three inversions of the close triad, lowest note inside the window
    std::vector<std::vector<int>> cands;
    for (int inv = 0; inv < 3; ++inv)
    {
        std::vector<int> v;
        int n = lo + ((pcs[inv] - lo) % 12 + 12) % 12;
        v.push_back (n);
        for (int k = 1; k < 3; ++k)
        {
            const int pc = pcs[(inv + k) % 3];
            int m = v.back() + 1;
            while (((m % 12) + 12) % 12 != pc) ++m;
            v.push_back (m);
        }
        cands.push_back (v);
    }
    std::vector<int> upper = cands[0];                     // root position
    if (prevUpper != nullptr && prevUpper->size() == 3)
    {
        int best = 1 << 30;
        for (auto& c : cands)
        {
            int cost = 0;
            for (int k = 0; k < 3; ++k) cost += std::abs (c[(size_t) k] - (*prevUpper)[(size_t) k]);
            cost = cost * 4 + std::abs (c[2] - (*prevUpper)[2]);     // ties: keep the top voice steady
            if (cost < best) { best = cost; upper = c; }
        }
    }
    if (upperOut != nullptr) *upperOut = upper;
    std::vector<int> notes;
    if (voicingType == triad)
        notes = upper;
    else if (voicingType == full)
        notes = { 36 + r, upper[0], upper[1], upper[2], upper[0] + 12 };
    else
        notes = { 36 + r, 36 + r + 7, upper[0], upper[2], upper[1] + 12 };
    std::sort (notes.begin(), notes.end());
    notes.erase (std::unique (notes.begin(), notes.end()), notes.end());
    return notes;
}

bool ChordModel::writeMidi (const juce::File& file) const
{
    if (empty()) return false;
    const int tpq = 960;
    // positions are in musical time (ticks), so the chords follow any tempo map in Cubase;
    // no tempo event is written, so importing the file cannot change the project tempo
    juce::MidiMessageSequence meta, notes;
    meta.addEvent (juce::MidiMessage::timeSignatureMetaEvent (num, den), 0);
    meta.addEvent (juce::MidiMessage::textMetaEvent (3, "LatmiyaChords"), 0);

    size_t i = 0;
    std::vector<int> prevUpper;
    while (i < bars.size())
    {
        size_t j = i;
        while (j < bars.size() && path[j] == path[i]) ++j;
        const int chord = path[i];
        const double t0 = std::max (0.0, bars[i].startPpq) * tpq, t1 = std::max (0.0, bars[j - 1].endPpq) * tpq;
        std::vector<int> upper;
        const auto pitches = voice (chord, voicing, smooth && ! prevUpper.empty() ? &prevUpper : nullptr, &upper);
        prevUpper = upper;
        if (t1 > t0)
        {
            for (int pitch : pitches)
            {
                notes.addEvent (juce::MidiMessage::noteOn (1, pitch, (juce::uint8) (pitch < 48 ? 80 : 90)), t0);
                notes.addEvent (juce::MidiMessage::noteOff (1, pitch), t1 - 1);
            }
            notes.addEvent (juce::MidiMessage::textMetaEvent (1, names[chord]), t0);   // chord name as a marker
        }
        i = j;
    }
    notes.updateMatchedPairs();
    juce::MidiFile mf;
    mf.setTicksPerQuarterNote (tpq);
    mf.addTrack (meta);
    mf.addTrack (notes);
    file.deleteFile();
    juce::FileOutputStream out (file);
    return out.openedOk() && mf.writeTo (out, 1);
}

bool ChordModel::writeBassMidi (const juce::File& file) const
{
    if (empty()) return false;
    const int tpq = 960;
    juce::MidiMessageSequence meta, notes;
    meta.addEvent (juce::MidiMessage::timeSignatureMetaEvent (num, den), 0);
    meta.addEvent (juce::MidiMessage::textMetaEvent (3, "LatmiyaChords bass"), 0);
    auto note = [&] (int pitch, double p0, double p1, int vel)
    {
        const double t0 = std::max (0.0, p0) * tpq, t1 = std::max (0.0, p1) * tpq;
        if (t1 <= t0) return;
        notes.addEvent (juce::MidiMessage::noteOn (1, pitch, (juce::uint8) vel), t0);
        notes.addEvent (juce::MidiMessage::noteOff (1, pitch), t1 - 1);
    };
    size_t i = 0;
    while (i < bars.size())
    {
        size_t j = i;
        while (j < bars.size() && path[j] == path[i]) ++j;
        note (36 + path[i] / 2, bars[i].startPpq, bars[j - 1].endPpq, 100);   // C2..B2, held for the whole chord
        i = j;
    }
    notes.updateMatchedPairs();
    juce::MidiFile mf;
    mf.setTicksPerQuarterNote (tpq);
    mf.addTrack (meta);
    mf.addTrack (notes);
    file.deleteFile();
    juce::FileOutputStream out (file);
    return out.openedOk() && mf.writeTo (out, 1);
}

juce::var ChordModel::toVar() const
{
    auto* o = new juce::DynamicObject();
    juce::Array<juce::var> n, bp, bv, lp, t, l;
    for (auto& s : names) n.add (s);
    for (double v : beatPpq) bp.add (v);
    for (float v : beatVoiced) bv.add (v);
    for (auto& row : beatLogp) { juce::Array<juce::var> r; for (float v : row) r.add (v); lp.add (r); }
    juce::Array<juce::var> bh;
    for (auto& row : beatHist) { juce::Array<juce::var> r; for (float v : row) r.add (v); bh.add (r); }
    o->setProperty ("hist", bh);
    o->setProperty ("rep_window", repWindow); o->setProperty ("rep_gap", repGap); o->setProperty ("rep_threshold", repThreshold);
    for (auto& row : transition) { juce::Array<juce::var> r; for (float v : row) r.add (v); t.add (r); }
    for (int v : locked) l.add (v);
    o->setProperty ("version", 2);
    o->setProperty ("voicing", voicing); o->setProperty ("smooth", smooth);
    o->setProperty ("names", n); o->setProperty ("beat_ppq", bp); o->setProperty ("beat_voiced", bv);
    o->setProperty ("logp", lp); o->setProperty ("transition", t); o->setProperty ("locked", l);
    o->setProperty ("lambda", lambda); o->setProperty ("beat_len", beatLen); o->setProperty ("shift", shift);
    o->setProperty ("num", num); o->setProperty ("den", den);
    o->setProperty ("maqam", maqamName); o->setProperty ("tonic", tonicName);
    o->setProperty ("home_chord", homeChord); o->setProperty ("maqam_conf", maqamConf);
    o->setProperty ("tempo_min", tempoMin); o->setProperty ("tempo_max", tempoMax);
    return juce::var (o);
}

void ChordModel::fromVar (const juce::var& v)
{
    if (! v.isObject() || (int) v["version"] != 2) return;     // states saved by version 1 are not restored
    ChordModel m;
    for (auto& s : *v["names"].getArray()) m.names.add (s.toString());
    for (auto& x : *v["beat_ppq"].getArray()) m.beatPpq.push_back ((double) x);
    for (auto& x : *v["beat_voiced"].getArray()) m.beatVoiced.push_back ((float) (double) x);
    for (auto& r : *v["logp"].getArray()) m.beatLogp.push_back (floats<24> (r));
    if (v["hist"].isArray())
        for (auto& r : *v["hist"].getArray()) m.beatHist.push_back (floats<24> (r));
    if (v.hasProperty ("rep_window"))
    {
        m.repWindow = (int) v["rep_window"]; m.repGap = (int) v["rep_gap"];
        m.repThreshold = (float) (double) v["rep_threshold"];
    }
    auto* T = v["transition"].getArray();
    for (int a = 0; a < 24; ++a) m.transition[(size_t) a] = floats<24> ((*T)[a]);
    m.lambda = (float) (double) v["lambda"]; m.beatLen = (double) v["beat_len"];
    m.num = (int) v["num"]; m.den = (int) v["den"]; m.shift = (int) v["shift"];
    m.tempoMin = (double) v["tempo_min"]; m.tempoMax = (double) v["tempo_max"];
    if (v.hasProperty ("maqam"))
    {
        m.maqamName = v["maqam"].toString(); m.tonicName = v["tonic"].toString();
        m.homeChord = v["home_chord"].toString(); m.maqamConf = (float) (double) v["maqam_conf"];
    }
    if (v.hasProperty ("voicing")) { m.voicing = juce::jlimit (0, 2, (int) v["voicing"]); m.smooth = (bool) v["smooth"]; }
    if (m.names.size() != 24 || m.beatLogp.size() != m.beatPpq.size() || m.beatVoiced.size() != m.beatPpq.size()
        || m.beatPpq.empty() || m.num < 1)
        return;
    m.rebuildBars();
    std::vector<int> lk;
    for (auto& x : *v["locked"].getArray()) lk.push_back ((int) x);
    if (lk.size() == m.bars.size()) m.locked = lk;
    *this = std::move (m);
}
