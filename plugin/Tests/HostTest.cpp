// Offline tests for LatmiyaChords, without Cubase.
//  1. host test : load the installed LatmiyaChords.vst3 like a DAW does, process audio with a moving
//                 transport, check the audio passes through unchanged, open the editor, save/restore state.
//  2. end-to-end: feed a real vocal through the plugin's processor with a simulated Cubase transport
//                 (tempo, 4/4, bar grid), let it capture, run the Python analysis, decode, write MIDI.
// Usage: LatmiyaHostTest <vocal.wav|mp3> <bpm> <first bar line in seconds> <out dir> [beat_times.txt first_bar_beat]
#include <juce_audio_processors/juce_audio_processors.h>
#include <map>
#include <set>
#include <juce_audio_formats/juce_audio_formats.h>
#include "../Source/PluginProcessor.h"

struct FakeTransport : juce::AudioPlayHead
{
    double bpm = 120, barOffsetPpq = 0, ppq = 0; bool playing = false;
    juce::Optional<PositionInfo> getPosition() const override
    {
        PositionInfo p;
        p.setIsPlaying (playing); p.setBpm (bpm); p.setPpqPosition (ppq);
        p.setTimeSignature (TimeSignature { 4, 4 });
        p.setPpqPositionOfLastBarStart (barOffsetPpq + std::floor ((ppq - barOffsetPpq) / 4.0) * 4.0);
        p.setTimeInSeconds (ppq * 60.0 / bpm);
        return p;
    }
};

static int fail (const juce::String& m) { std::cout << "FAIL: " << m << std::endl; return 1; }

static int hostTest()
{
    const auto file = juce::File::getSpecialLocation (juce::File::userHomeDirectory)
                          .getChildFile ("Library/Audio/Plug-Ins/VST3/LatmiyaChords.vst3");
    juce::AudioPluginFormatManager fm;
    juce::addDefaultFormatsToManager (fm);
    juce::OwnedArray<juce::PluginDescription> types;
    for (auto* f : fm.getFormats())
        if (f->getName() == "VST3") f->findAllTypesForFile (types, file.getFullPathName());
    if (types.isEmpty()) return fail ("VST3 not found or not loadable: " + file.getFullPathName());
    juce::String err;
    auto inst = fm.createPluginInstance (*types[0], 48000.0, 512, err);
    if (inst == nullptr) return fail ("could not instantiate: " + err);
    std::cout << "loaded " << inst->getName() << " (" << types[0]->pluginFormatName << ", "
              << inst->getTotalNumInputChannels() << " in / " << inst->getTotalNumOutputChannels() << " out)" << std::endl;
    FakeTransport tp; tp.bpm = 90; tp.playing = true;
    inst->setPlayHead (&tp);
    inst->prepareToPlay (48000.0, 512);
    juce::AudioBuffer<float> buf (2, 512);
    juce::MidiBuffer midi;
    juce::Random rng (1);
    float maxDiff = 0;
    for (int b = 0; b < 400; ++b)
    {
        for (int c = 0; c < 2; ++c) for (int i = 0; i < 512; ++i) buf.setSample (c, i, rng.nextFloat() - 0.5f);
        juce::AudioBuffer<float> ref (buf);
        inst->processBlock (buf, midi);
        for (int c = 0; c < 2; ++c) for (int i = 0; i < 512; ++i) maxDiff = juce::jmax (maxDiff, std::abs (buf.getSample (c, i) - ref.getSample (c, i)));
        tp.ppq += 512 / 48000.0 * tp.bpm / 60.0;
    }
    std::cout << "audio pass-through, max difference: " << maxDiff << std::endl;
    if (maxDiff != 0.0f) return fail ("plugin changes the audio");
    std::unique_ptr<juce::AudioProcessorEditor> ed (inst->createEditorAndMakeActive());
    if (ed == nullptr) return fail ("no editor");
    std::cout << "editor opened: " << ed->getWidth() << " x " << ed->getHeight() << std::endl;
    ed.reset();
    juce::MemoryBlock state;
    inst->getStateInformation (state);
    inst->setStateInformation (state.getData(), (int) state.getSize());
    inst->releaseResources();
    std::cout << "state save/restore ok (" << state.getSize() << " bytes)" << std::endl << "HOST TEST PASSED" << std::endl;
    return 0;
}

static bool waitFor (LatmiyaProcessor& p, LatmiyaProcessor::State s, int seconds)
{
    for (int i = 0; i < seconds * 10 && p.getState() != s; ++i)
        juce::MessageManager::getInstance()->runDispatchLoopUntil (100);
    return p.getState() == s;
}

// beat k of the song is at beatTimes[k] seconds; a perfect tempo detection would put it at ppq k
static double timeToPpq (const std::vector<double>& bt, double t)
{
    if (t <= bt.front()) return (t - bt.front()) / (bt[1] - bt[0]);
    if (t >= bt.back()) return (double) (bt.size() - 1) + (t - bt.back()) / (bt.back() - bt[bt.size() - 2]);
    const auto k = (size_t) (std::upper_bound (bt.begin(), bt.end(), t) - bt.begin()) - 1;
    return (double) k + (t - bt[k]) / (bt[k + 1] - bt[k]);
}

// tempo-map mode when beatTimes is given (the transport follows the song's own drifting beats)
static int endToEnd (juce::File vocal, double bpm, double firstBarSec, juce::File outDir,
                     std::vector<double> beatTimes = {}, int firstBarBeat = 0)
{
    juce::AudioFormatManager afm; afm.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> rd (afm.createReaderFor (vocal));
    if (rd == nullptr) return fail ("cannot read " + vocal.getFullPathName());
    const double sr = rd->sampleRate; const int block = 512;
    LatmiyaProcessor p;
    FakeTransport tp; tp.bpm = bpm; tp.barOffsetPpq = std::fmod (firstBarSec * bpm / 60.0, 4.0);
    const bool mapMode = beatTimes.size() > 2;
    if (mapMode) { tp.barOffsetPpq = (double) (firstBarBeat % 4); tp.ppq = timeToPpq (beatTimes, 0.0); }
    p.setPlayHead (&tp);
    p.setPlayConfigDetails (2, 2, sr, block);
    p.prepareToPlay (sr, block);
    p.setNonRealtime (true);                            // like Cubase's offline export: faster than real time
    p.arm();
    juce::AudioBuffer<float> buf (2, block); juce::MidiBuffer midi;
    tp.playing = true;
    const auto t0 = juce::Time::getMillisecondCounterHiRes();
    for (juce::int64 pos = 0; pos < rd->lengthInSamples; pos += block)
    {
        buf.clear();
        rd->read (&buf, 0, block, pos, true, true);
        if (mapMode)
        {
            const double t = (double) pos / sr, dt = block / sr;
            tp.ppq = timeToPpq (beatTimes, t);
            tp.bpm = (timeToPpq (beatTimes, t + dt) - tp.ppq) / dt * 60.0;
        }
        p.processBlock (buf, midi);
        if (! mapMode) tp.ppq += block / sr * bpm / 60.0;
    }
    if (mapMode) tp.ppq = timeToPpq (beatTimes, (double) rd->lengthInSamples / sr);
    tp.playing = false;
    p.processBlock (buf, midi);                          // transport stopped -> capture ends
    std::cout << "captured " << rd->lengthInSamples / sr << " s of audio in " << (juce::Time::getMillisecondCounterHiRes() - t0) / 1000.0 << " s" << std::endl;
    juce::MessageManager::getInstance()->runDispatchLoopUntil (300);
    std::cout << "status: " << p.getStatus() << std::endl;
    if (p.getState() != LatmiyaProcessor::State::captured) return fail ("capture did not finish");
    p.analyse();
    if (! waitFor (p, LatmiyaProcessor::State::ready, 300)) return fail ("analysis: " + p.getStatus());
    std::cout << "status: " << p.getStatus() << std::endl;
    auto& m = p.model;
    juce::String first; for (int b = 0; b < juce::jmin (12, (int) m.bars.size()); ++b) first << m.names[m.path[(size_t) b]] << " ";
    std::cout << "first 12 bars: " << first << std::endl;
    // check-first hint: unlocked bars only, ordered by the gap between the two best chords
    {
        auto gap = [&] (int b) { std::array<float, 24> e; for (int c = 0; c < 24; ++c) e[(size_t) c] = m.score ((size_t) b, c);
                                 std::sort (e.begin(), e.end()); return e[23] - e[22]; };
        auto cf = m.checkFirst (3);
        if (cf.size() != 3) return fail ("checkFirst size");
        for (size_t i = 1; i < cf.size(); ++i) if (gap (cf[i]) < gap (cf[i - 1])) return fail ("checkFirst order");
        for (int b = 0; b < (int) m.bars.size(); ++b)
            if (std::find (cf.begin(), cf.end(), b) == cf.end() && gap (b) < gap (cf.back())) return fail ("checkFirst missed a bar");
        p.lockBar (cf[0], m.path[(size_t) cf[0]]);
        auto cf2 = m.checkFirst (3);
        if (std::find (cf2.begin(), cf2.end(), cf[0]) != cf2.end()) return fail ("checkFirst returned a locked bar");
        p.lockBar (cf[0], -1);
        std::cout << "check first: bars " << cf[0] + 1 << ", " << cf[1] + 1 << ", " << cf[2] + 1 << ": ok" << std::endl;
    }
    // lock bar 3 to its best alternative and check that the lock holds after re-decoding
    const int alt = m.alternative (2, 0);
    p.lockBar (2, alt);
    if (m.path[2] != alt) return fail ("lock did not hold");
    std::cout << "locked bar 3 to " << m.names[alt] << ": ok" << std::endl;
    p.lockBar (2, -1);
    outDir.createDirectory();

    // repeats: dump the C++ result for comparison with src/repeats.py, then apply + undo
    {
        juce::Array<juce::var> all;
        int withRep = 0, target = -1;
        for (int b = 0; b < (int) m.bars.size(); ++b)
        {
            juce::Array<juce::var> r; for (int x : m.repeatsOf (b)) r.add (x);
            withRep += r.size() > 0; if (target < 0 && r.size() >= 2) target = b;
            all.add (r);
        }
        outDir.getChildFile ("cpp_repeats.json").replaceWithText (juce::JSON::toString (juce::var (all)));
        std::cout << "repeats: " << withRep << " of " << m.bars.size() << " bars have a repeat" << std::endl;
        // "Apply to repeats" is no longer in the window; a short song may have no repeated bar: skip, do not fail
        if (target < 0)
            std::cout << "apply to repeats: skipped (no repeated bar in this recording)" << std::endl;
        else
        {
            const auto before = m.locked;
            const int alt = m.alternative (target, 0);
            p.lockBar (target, alt);
            const auto reps = p.pendingRepeats();
            p.applyToRepeats();
            int set = 0; for (int b : reps) set += m.locked[(size_t) b] == alt && m.path[(size_t) b] == alt;
            std::cout << "apply to repeats: bar " << m.position (target) << " -> " << m.names[alt] << ", " << set << " of "
                      << reps.size() << " repeats set" << std::endl;
            if (reps.empty() || set != (int) reps.size()) return fail ("apply to repeats");
            p.undo();
            if (m.locked[(size_t) target] != alt) return fail ("undo should only revert the apply");
            for (int b : reps) if (m.locked[(size_t) b] >= 0) return fail ("undo left a repeat locked");
            p.lockBar (target, -1);
            if (m.locked != before) return fail ("locks not back to the start");
            std::cout << "undo: ok" << std::endl;
        }
    }

    // preview: a click sounds with the transport stopped, then stops; play-along sounds while playing
    {
        auto rms = [] (const juce::AudioBuffer<float>& b) { return b.getRMSLevel (0, 0, b.getNumSamples()); };
        juce::AudioBuffer<float> silent (2, block);
        tp.playing = false;
        silent.clear(); p.processBlock (silent, midi);
        if (rms (silent) != 0.0f) return fail ("output not silent before preview");
        p.preview (m.path[0]);
        float peak = 0;
        for (int i = 0; i < (int) (0.5 * sr / block); ++i) { silent.clear(); p.processBlock (silent, midi); peak = juce::jmax (peak, rms (silent)); }
        float after = 0;
        for (int i = 0; i < (int) (3.0 * sr / block); ++i) { silent.clear(); p.processBlock (silent, midi); after = rms (silent); }
        std::cout << "preview click: rms " << peak << " while sounding, " << after << " 3 s later" << std::endl;
        if (peak < 1e-3f || after != 0.0f) return fail ("preview click");
        // offline rendering (export) must never contain the preview pad
        p.playAlong = true; tp.playing = true; tp.ppq = m.bars[3].startPpq + 0.1;
        silent.clear(); p.processBlock (silent, midi);
        if (rms (silent) != 0.0f) return fail ("play along sounded during offline rendering");
        std::cout << "play along during offline export: silent (as intended)" << std::endl;
        p.setNonRealtime (false);
        float along = 0;
        for (int i = 0; i < (int) (0.5 * sr / block); ++i) { silent.clear(); p.processBlock (silent, midi); along = juce::jmax (along, rms (silent)); tp.ppq += block / sr * tp.bpm / 60.0; }
        p.playAlong = false; tp.playing = false;
        for (int i = 0; i < (int) (3.0 * sr / block); ++i) { silent.clear(); p.processBlock (silent, midi); }
        std::cout << "play along: rms " << along << " during playback, " << rms (silent) << " after turning it off" << std::endl;
        if (along < 1e-3f || rms (silent) != 0.0f) return fail ("play along");
    }
    // bar shift: regroup the same beats 0-3 beats later, then come back
    juce::Array<juce::var> shifts;
    for (int sh = 0; sh < 4; ++sh)
    {
        if (sh > 0) p.shiftBars (+1);
        if (m.shift != sh) return fail ("shift is " + juce::String (m.shift) + ", expected " + juce::String (sh));
        juce::Array<juce::var> bars;
        for (size_t b = 0; b < m.bars.size(); ++b)
            bars.add (juce::Array<juce::var> { m.bars[b].startPpq, m.bars[b].endPpq, m.path[b] });
        auto* o = new juce::DynamicObject(); o->setProperty ("shift", sh); o->setProperty ("bars", bars);
        shifts.add (juce::var (o));
        std::cout << "shift +" << sh << ": " << m.bars.size() << " bars, first bar at " << m.position (sh > 0 ? 1 : 0) << std::endl;
    }
    p.shiftBars (+1);
    if (m.shift != 0) return fail ("shift did not wrap back to 0");
    outDir.getChildFile ("shifts.json").replaceWithText (juce::JSON::toString (juce::var (shifts)));
    // chord variety: distinct chords at 0 / 0.5 / 1, the setting is saved, and the default is restored
    {
        auto distinct = [&] { std::set<int> u (m.path.begin(), m.path.end()); return (int) u.size(); };
        if (p.getVariety() != 0.5f || m.variety != 0.5f) return fail ("variety default is not 0.5");
        int d[3]; const float vs[3] = { 0.0f, 0.5f, 1.0f };
        for (int i = 0; i < 3; ++i) { p.setVariety (vs[i]); d[i] = distinct(); }
        std::cout << "variety 0 / 0.5 / 1: " << d[0] << " / " << d[1] << " / " << d[2] << " distinct chords" << std::endl;
        if (d[2] < d[0]) return fail ("variety 1 gives fewer chords than variety 0");
        p.setVariety (0.0f);
        juce::MemoryBlock st0; p.getStateInformation (st0);
        LatmiyaProcessor q; q.setStateInformation (st0.getData(), (int) st0.getSize());
        if (q.getVariety() != 0.0f || q.model.variety != 0.0f || q.model.path != m.path) return fail ("variety not restored from the project");
        p.setVariety (0.5f);
    }
    // write the C++ decoding for comparison with the Python decoder (src/plugin_parity.py)
    juce::Array<juce::var> path; for (int c : m.path) path.add (c);
    outDir.getChildFile ("cpp_path.json").replaceWithText (juce::JSON::toString (juce::var (path)));
    juce::MemoryBlock st; p.getStateInformation (st);
    outDir.getChildFile ("plugin_state.json").replaceWithData (st.getData(), st.getSize());
    if (! m.writeMidi (outDir.getChildFile ("chords.mid"))) return fail ("MIDI not written");
    // voicings: every exported chord has exactly its 3 pitch classes, the right note count,
    // and smooth voice-leading moves the upper voices less than root position
    for (int v = 0; v < 3; ++v)
        for (bool sm : { false, true })
        {
            m.voicing = v; m.smooth = sm;
            const auto f = outDir.getChildFile ("chords_v" + juce::String (v) + (sm ? "_smooth" : "") + ".mid");
            if (! m.writeMidi (f)) return fail ("voiced MIDI not written");
            juce::FileInputStream in (f); juce::MidiFile mf; mf.readFrom (in);
            std::map<double, std::vector<int>> at;
            for (auto* ev : *mf.getTrack (1)) if (ev->message.isNoteOn()) at[ev->message.getTimeStamp()].push_back (ev->message.getNoteNumber());
            int bad = 0; double move = 0; std::vector<int> prev;
            for (auto& [t, ns] : at)
            {
                std::sort (ns.begin(), ns.end());
                size_t b = 0; while (b + 1 < m.bars.size() && m.bars[b + 1].startPpq * 960 <= t + 1.0) ++b;
                const int c = m.path[b], r = c / 2;
                std::set<int> want { r % 12, (r + (c % 2 ? 3 : 4)) % 12, (r + 7) % 12 }, got;
                for (int n : ns) got.insert (n % 12);
                // spread can merge its low fifth with the upper triad's lowest note: 4 notes, still the chord
                const bool countOk = v == 0 ? ns.size() == 3 : v == 1 ? ns.size() == 5 : (ns.size() == 4 || ns.size() == 5);
                bad += got != want || ! countOk;
                std::vector<int> up (ns.end() - 3, ns.end());          // top three voices
                if (! prev.empty()) for (int k = 0; k < 3; ++k) move += std::abs (up[(size_t) k] - prev[(size_t) k]);
                prev = up;
            }
            std::cout << "voicing " << (v == 0 ? "triad " : v == 1 ? "full  " : "spread") << (sm ? " smooth" : "       ")
                      << ": " << at.size() << " chords, " << bad << " wrong, top voices move "
                      << juce::String (move / juce::jmax (1, (int) at.size() - 1), 2) << " semitones per change" << std::endl;
            if (bad) return fail ("voicing produced wrong notes");
        }
    m.voicing = ChordModel::full; m.smooth = true;
    // bass: one held note per chord region, or one note per beat; every note on the chord root
    {
        int regions = 0; for (size_t b = 0; b < m.bars.size(); ++b) regions += (b == 0 || m.path[b] != m.path[b - 1]);
        int beats = 0;                                    // chord regions that end after bar 1 (MIDI cannot start before it)
        { size_t i = 0; while (i < m.bars.size()) { size_t j = i; while (j < m.bars.size() && m.path[j] == m.path[i]) ++j; beats += m.bars[j - 1].endPpq > 0.0; i = j; } }
        for (bool every : { true })
        {
            const auto f = outDir.getChildFile ("bass_held.mid");
            if (! m.writeBassMidi (f)) return fail ("bass MIDI not written");
            juce::FileInputStream in (f); juce::MidiFile mf; mf.readFrom (in);
            int ons = 0, wrong = 0;
            const auto* tr = mf.getTrack (1);
            for (auto* ev : *tr)
                if (ev->message.isNoteOn())
                {
                    ++ons;
                    const double ppq = ev->message.getTimeStamp() / 960.0;
                    size_t b = 0; while (b + 1 < m.bars.size() && m.bars[b + 1].startPpq <= ppq + 1.0 / 960.0) ++b;   // MIDI ticks are rounded
                    wrong += ev->message.getNoteNumber() != 36 + m.path[b] / 2;
                }
            std::cout << "bass held: " << ons << " notes (expected "
                      << (every ? beats : regions) << "), " << wrong << " not on the chord root" << std::endl;
            if (ons != (every ? beats : regions) || wrong != 0) return fail ("bass MIDI wrong");
        }
    }
    LatmiyaProcessor q; q.setStateInformation (st.getData(), (int) st.getSize());
    if (q.model.path != m.path) return fail ("restored project gives different chords");
    std::cout << "MIDI written, project state restores the same chords" << std::endl;
    // the window with real results: maqam estimate shown, and a screenshot for review
    std::cout << "maqam estimate: " << m.maqamName << " on " << m.tonicName << ", home chord " << m.homeChord
              << " (" << m.maqamConf << ")" << std::endl;
    if (m.maqamName.isEmpty()) return fail ("no maqam estimate from the helper");
    {
        std::unique_ptr<juce::AudioProcessorEditor> ed2 (p.createEditorAndMakeActive());
        ed2->setSize (1180, 300);
        juce::MessageManager::getInstance()->runDispatchLoopUntil (200);
        auto img = ed2->createComponentSnapshot (ed2->getLocalBounds(), true, 2.0f);
        juce::FileOutputStream out (outDir.getChildFile ("ui.png"));
        out.setPosition (0); out.truncate();
        juce::PNGImageFormat().writeImageToStream (img, out);
        std::cout << "editor screenshot: " << outDir.getChildFile ("ui.png").getFullPathName() << std::endl;
        p.editorBeingDeleted (ed2.get());
    }
    std::cout << "END-TO-END TEST PASSED" << std::endl;
    return 0;
}

int main (int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI gui;
    if (hostTest() != 0) return 1;
    if (argc < 5) return 0;
    std::vector<double> beats;                           // optional: file of beat times -> tempo-map mode
    if (argc >= 7)
        for (auto& line : juce::StringArray::fromLines (juce::File (juce::String::fromUTF8 (argv[5])).loadFileAsString()))
            if (line.trim().isNotEmpty()) beats.push_back (line.getDoubleValue());
    return endToEnd (juce::File (juce::String::fromUTF8 (argv[1])), std::atof (argv[2]), std::atof (argv[3]),
                     juce::File (juce::String::fromUTF8 (argv[4])), beats, argc >= 7 ? std::atoi (argv[6]) : 0);
}
