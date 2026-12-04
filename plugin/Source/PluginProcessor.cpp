#include "PluginProcessor.h"
#include "PluginEditor.h"

//==============================================================================
// Runs src/plugin_helper.py with the project's Python environment, off the message thread.
class LatmiyaProcessor::AnalysisThread : public juce::Thread
{
public:
    AnalysisThread (juce::File audio, juce::File session, juce::File out)
        : juce::Thread ("LatmiyaChords analysis"), audioFile (audio), sessionFile (session), outFile (out) {}

    // The project folder (with src/plugin_helper.py and .venv). In order: the LATMIYA_PROJECT_DIR environment
    // variable, the path written by plugin/install_mac.sh in
    // ~/Library/Application Support/LatmiyaChords/project_dir.txt, then the folder the plugin was built from.
    static juce::File projectDir()
    {
        const auto env = juce::SystemStats::getEnvironmentVariable ("LATMIYA_PROJECT_DIR", {});
        if (env.isNotEmpty() && juce::File (env).getChildFile ("src/plugin_helper.py").existsAsFile())
            return juce::File (env);
        const auto cfg = juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory)
                             .getChildFile ("Application Support/LatmiyaChords/project_dir.txt");
        if (cfg.existsAsFile())
        {
            const juce::File dir (cfg.loadFileAsString().trim());
            if (dir.getChildFile ("src/plugin_helper.py").existsAsFile())
                return dir;
        }
        return juce::File (LATMIYA_PROJECT_DIR);
    }

    void run() override
    {
        const auto project = projectDir();
        const auto python = project.getChildFile (".venv/bin/python");
        const auto helper = project.getChildFile ("src/plugin_helper.py");
        if (! python.existsAsFile() || ! helper.existsAsFile())
        {
            message = "Python helper not found in " + project.getFullPathName() + " (run plugin/install_mac.sh)";
            finished = true;
            return;
        }
        juce::ChildProcess proc;
        juce::StringArray args { python.getFullPathName(), helper.getFullPathName(),
                                 "--audio", audioFile.getFullPathName(),
                                 "--session", sessionFile.getFullPathName(),
                                 "--out", outFile.getFullPathName() };
        if (! proc.start (args))
        {
            message = "Could not start Python";
            finished = true;
            return;
        }
        while (proc.isRunning())
        {
            if (threadShouldExit()) { proc.kill(); finished = true; return; }
            wait (200);
        }
        output = proc.readAllProcessOutput();
        finished = true;
    }

    juce::File audioFile, sessionFile, outFile;
    juce::String message, output;
    std::atomic<bool> finished { false };
};

//==============================================================================
LatmiyaProcessor::LatmiyaProcessor()
    : AudioProcessor (BusesProperties().withInput ("Input", juce::AudioChannelSet::stereo(), true)
                                       .withOutput ("Output", juce::AudioChannelSet::stereo(), true))
{
    writerThread.startThread();
    for (int i = 0; i < 8; ++i) synth.addVoice (new PreviewVoice());
    synth.addSound (new PreviewSound());
    modelChanged();                                      // builds the preview voicing table
    startTimerHz (10);
}

LatmiyaProcessor::~LatmiyaProcessor()
{
    stopTimer();
    if (analysisThread) analysisThread->stopThread (3000);
    {
        const juce::SpinLock::ScopedLockType sl (writerLock);
        writer.reset();
    }
    writerThread.stopThread (2000);
}

bool LatmiyaProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    const auto out = layouts.getMainOutputChannelSet();
    return (out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo())
           && out == layouts.getMainInputChannelSet();
}

void LatmiyaProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    sr = sampleRate;
    mono.setSize (1, juce::jmax (samplesPerBlock, 512));
    previewBuf.setSize (2, juce::jmax (samplesPerBlock, 512));
    synth.setCurrentPlaybackSampleRate (sampleRate);
}

void LatmiyaProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;
    auto* ph = getPlayHead();
    const auto pos = ph != nullptr ? ph->getPosition() : juce::Optional<juce::AudioPlayHead::PositionInfo>();
    captureBlock (buffer, pos);          // reads the dry vocal first
    previewBlock (buffer, pos);          // then adds the preview pad (silent unless used)
}

void LatmiyaProcessor::previewBlock (juce::AudioBuffer<float>& buffer, const juce::Optional<juce::AudioPlayHead::PositionInfo>& pos)
{
    const int n = buffer.getNumSamples();
    juce::MidiBuffer m;
    auto allOff = [&] { for (auto& s : sounding) if (s >= 0) { m.addEvent (juce::MidiMessage::noteOff (1, s), 0); s = -1; } };
    auto play = [&] (int chord)
    {
        std::array<int, 8> notes {};
        {
            const juce::SpinLock::ScopedTryLockType sl (scheduleLock);
            if (! sl.isLocked()) return;
            notes = previewNotes[(size_t) chord];
        }
        for (size_t i = 0; i < notes.size(); ++i)
            if (notes[i] >= 0) { m.addEvent (juce::MidiMessage::noteOn (1, notes[i], (juce::uint8) 100), 0); sounding[i] = notes[i]; }
    };
    const int clicked = pendingPreview.exchange (-1);
    if (clicked >= 0)                                    // a click: play that chord for ~1.3 s
    {
        allOff(); play (clicked); previewLeft = (int) (1.3 * sr); alongChord = -1;
    }
    else if (previewLeft > 0 && (previewLeft -= n) <= 0)
        allOff();

    const auto st = state.load();
    const bool along = playAlong.load() && ! isNonRealtime() && st != State::armed && st != State::recording
                       && pos.hasValue() && pos->getIsPlaying() && pos->getPpqPosition().hasValue();
    if (previewLeft <= 0)
    {
        if (along)
        {
            int c = alongChord;
            {                                            // release the lock before play() takes it again
                const juce::SpinLock::ScopedTryLockType sl (scheduleLock);
                if (sl.isLocked())
                {
                    const double p = *pos->getPpqPosition();
                    auto it = std::upper_bound (schedule.begin(), schedule.end(), p,
                                                [] (double v, const std::pair<double, int>& e) { return v < e.first; });
                    c = it == schedule.begin() ? -1 : std::prev (it)->second;
                }
            }
            if (c != alongChord) { allOff(); if (c >= 0) play (c); alongChord = c; }
        }
        else if (alongChord >= 0) { allOff(); alongChord = -1; }
    }
    if (m.isEmpty() && ! synth.getVoice (0)->isVoiceActive())
    {
        bool any = false;
        for (int i = 0; i < synth.getNumVoices(); ++i) any = any || synth.getVoice (i)->isVoiceActive();
        if (! any) return;                               // nothing sounding: leave the audio untouched
    }
    for (int off = 0; off < n; off += previewBuf.getNumSamples())
    {
        const int len = juce::jmin (previewBuf.getNumSamples(), n - off);
        previewBuf.clear();
        juce::MidiBuffer chunk;
        if (off == 0) chunk = m;
        synth.renderNextBlock (previewBuf, chunk, 0, len);
        for (int c = 0; c < buffer.getNumChannels(); ++c)
            buffer.addFrom (c, off, previewBuf, juce::jmin (c, 1), 0, len);
    }
}

void LatmiyaProcessor::captureBlock (juce::AudioBuffer<float>& buffer, const juce::Optional<juce::AudioPlayHead::PositionInfo>& pos)
{
    const auto st = state.load();
    if (st != State::armed && st != State::recording)
        return;
    if (! pos.hasValue()) return;
    const bool playing = pos->getIsPlaying();
    const auto ppq = pos->getPpqPosition();
    const auto bpm = pos->getBpm();
    const int n = buffer.getNumSamples();

    if (st == State::armed)
    {
        if (! playing || ! ppq.hasValue() || ! bpm.hasValue()) return;
        startPpq = *ppq; expectedPpq = *ppq; capBpm = *bpm;
        const auto ts = pos->getTimeSignature();
        capNum = ts.hasValue() ? ts->numerator : 4;
        capDen = ts.hasValue() ? ts->denominator : 4;
        const auto lastBar = pos->getPpqPositionOfLastBarStart();
        barPpq = lastBar.hasValue() ? *lastBar : 0.0;
        jumped = false; droppedSamples = 0; samplesCaptured = 0; mapCount = 0;
        state = State::recording;
    }
    else
    {
        if (! playing || ! ppq.hasValue())
        {
            endPpq = expectedPpq.load(); state = State::captured; return;
        }
        if (std::abs (*ppq - expectedPpq.load()) > 0.05)    // the user moved the playhead
        {
            endPpq = expectedPpq.load(); jumped = true; state = State::captured; return;
        }
    }
    // tempo map: where this block starts, in seconds into the capture and in Cubase's musical time
    // (follows any tempo track, e.g. one written by Cubase's Tempo Detection)
    if (const int k = mapCount.load(); k < (int) tempoMap.size())
    {
        tempoMap[(size_t) k] = { (double) samplesCaptured.load() / sr, *ppq };
        mapCount = k + 1;
    }

    // mono mix of the vocal into the background writer
    const juce::SpinLock::ScopedTryLockType sl (writerLock);
    if (sl.isLocked() && writer != nullptr)
    {
        const int chs = buffer.getNumChannels();
        for (int off = 0; off < n; off += mono.getNumSamples())
        {
            const int len = juce::jmin (mono.getNumSamples(), n - off);
            mono.copyFrom (0, 0, buffer, 0, off, len);
            for (int c = 1; c < chs; ++c) mono.addFrom (0, 0, buffer, c, off, len);
            if (chs > 1) mono.applyGain (0, 0, len, 1.0f / (float) chs);
            const float* data[1] = { mono.getReadPointer (0) };
            bool ok = writer->write (data, len);
            // offline rendering runs faster than real time: waiting for the disk writer is allowed there
            for (int tries = 0; ! ok && isNonRealtime() && tries < 5000; ++tries)
            {
                juce::Thread::sleep (1);
                ok = writer->write (data, len);
            }
            if (! ok) droppedSamples += len;
        }
    }
    samplesCaptured = samplesCaptured.load() + n;
    expectedPpq = *ppq + n / sr * (bpm.hasValue() ? *bpm : capBpm.load()) / 60.0;
}

//==============================================================================
void LatmiyaProcessor::arm()
{
    if (state == State::analysing) return;
    captureDir = juce::File::getSpecialLocation (juce::File::tempDirectory)
                     .getChildFile ("LatmiyaChords").getChildFile (juce::Uuid().toString());
    captureDir.createDirectory();
    captureFile = captureDir.getChildFile ("capture.wav");

    juce::WavAudioFormat wav;
    std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream> (captureFile);
    auto w = wav.createWriterFor (stream, juce::AudioFormatWriterOptions{}.withSampleRate (sr)
                                                                         .withNumChannels (1)
                                                                         .withBitsPerSample (24));
    if (w == nullptr) { state = State::error; setStatus ("Could not create the capture file"); return; }
    {
        const juce::SpinLock::ScopedLockType sl (writerLock);
        writer = std::make_unique<juce::AudioFormatWriter::ThreadedWriter> (w.release(), writerThread, 1 << 20);   // ~22 s at 48 kHz
    }
    state = State::armed;
    setStatus ("Armed: start playback in Cubase from where the vocal begins (ideally bar 1).");
}

void LatmiyaProcessor::stopCapture()
{
    if (state == State::recording) { endPpq = expectedPpq.load(); state = State::captured; }
    else if (state == State::armed) { finishCapture(); state = State::idle; setStatus ("Capture cancelled."); }
}

void LatmiyaProcessor::finishCapture()
{
    const juce::SpinLock::ScopedLockType sl (writerLock);
    writer.reset();                                          // flushes the WAV to disk
}

void LatmiyaProcessor::analyse()
{
    if (state != State::captured && state != State::ready && state != State::error) return;
    if (! captureFile.existsAsFile()) { setStatus ("Nothing captured yet."); return; }
    auto* o = new juce::DynamicObject();
    o->setProperty ("start_ppq", startPpq.load()); o->setProperty ("end_ppq", endPpq.load());
    o->setProperty ("bpm", capBpm.load()); o->setProperty ("num", capNum.load());
    o->setProperty ("den", capDen.load()); o->setProperty ("bar_ppq", barPpq.load());
    juce::Array<juce::var> map;                          // every 4th block (~40 ms) plus the last one
    const int k = mapCount.load();
    for (int i = 0; i < k; ++i)
        if (i % 4 == 0 || i == k - 1)
            map.add (juce::Array<juce::var> { tempoMap[(size_t) i].first, tempoMap[(size_t) i].second });
    o->setProperty ("tempo_map", map);
    const auto session = captureDir.getChildFile ("session.json");
    session.replaceWithText (juce::JSON::toString (juce::var (o)));
    const auto out = captureDir.getChildFile ("result.json");
    out.deleteFile();
    analysisThread = std::make_unique<AnalysisThread> (captureFile, session, out);
    analysisThread->startThread();
    state = State::analysing;
    setStatus ("Analysing the vocal (pitch tracking + model)...");
}

void LatmiyaProcessor::shiftBars (int delta)
{
    if (model.empty()) return;
    model.setShift (model.shift + delta);
    model.decode (stability);
    setStatus (model.shift == 0 ? "Bars on Cubase's bar lines." :
               "Bars start " + juce::String (model.shift) + " beat" + (model.shift > 1 ? "s" : "") + " after Cubase's bar lines (locks cleared).");
}

void LatmiyaProcessor::lockBar (int bar, int chord)
{
    if (bar < 0 || bar >= (int) model.locked.size()) return;
    saveUndo();
    model.locked[(size_t) bar] = chord;
    model.decode (stability);
    selectedBar = chord >= 0 ? bar : -1;
    if (chord >= 0)
    {
        setStatus ("Bar " + model.position (bar) + " locked to " + model.names[chord] + ". Right-click to unlock.");
    }
    else
        modelChanged();
}

std::vector<int> LatmiyaProcessor::pendingRepeats() const
{
    std::vector<int> out;
    if (selectedBar < 0 || selectedBar >= (int) model.locked.size()) return out;
    for (int b : model.repeatsOf (selectedBar))
        if (model.locked[(size_t) b] < 0 && model.path[(size_t) b] != model.locked[(size_t) selectedBar])
            out.push_back (b);
    return out;
}

void LatmiyaProcessor::applyToRepeats()
{
    const auto reps = pendingRepeats();
    if (reps.empty()) return;
    saveUndo();
    const int chord = model.locked[(size_t) selectedBar];
    for (int b : reps) model.locked[(size_t) b] = chord;
    model.decode (stability);
    setStatus (model.names[chord] + " copied to " + juce::String ((int) reps.size()) + " repeat(s) of bar "
               + model.position (selectedBar) + ". Undo reverts it.");
}

void LatmiyaProcessor::undo()
{
    if (undoLocks.empty() || undoLocks.size() != model.locked.size()) { undoLocks.clear(); return; }
    model.locked = undoLocks;
    undoLocks.clear();
    model.decode (stability);
    selectedBar = -1;
    setStatus ("Undone.");
}

void LatmiyaProcessor::modelChanged()
{
    std::vector<std::pair<double, int>> s;
    for (size_t b = 0; b < model.bars.size() && b < model.path.size(); ++b)
        s.push_back ({ model.bars[b].startPpq, model.path[b] });
    // preview uses the export voicing (root position; a triad gets the bass note added)
    std::array<std::array<int, 8>, 24> table {};
    for (int c = 0; c < 24; ++c)
    {
        auto v = ChordModel::voice (c, model.voicing, nullptr);
        if (model.voicing == ChordModel::triad) v.insert (v.begin(), 36 + c / 2);
        table[(size_t) c].fill (-1);
        for (size_t i = 0; i < v.size() && i < 8; ++i) table[(size_t) c][i] = v[i];
    }
    {
        const juce::SpinLock::ScopedLockType sl (scheduleLock);
        schedule.swap (s);
        previewNotes = table;
    }
    ++modelVersion;
}

void LatmiyaProcessor::timerCallback()
{
    if (state == State::captured && writer != nullptr)
    {
        finishCapture();
        const double bars = (endPpq.load() - startPpq.load()) / (4.0 * capNum.load() / capDen.load());
        double lo = 1e9, hi = 0;                          // tempo range seen in the map (per ~1 s)
        const int k = mapCount.load();
        for (int i = 0, step = juce::jmax (1, (int) (sr / 512)); i + step < k; i += step)
        {
            const auto& a = tempoMap[(size_t) i]; const auto& b = tempoMap[(size_t) (i + step)];
            if (b.first > a.first) { const double t = (b.second - a.second) / (b.first - a.first) * 60.0; lo = juce::jmin (lo, t); hi = juce::jmax (hi, t); }
        }
        const juce::String tempo = hi <= 0 ? juce::String (capBpm.load(), 1) + " BPM"
                                 : std::abs (hi - lo) < 0.2 ? juce::String ((lo + hi) / 2, 1) + " BPM"
                                 : "tempo map " + juce::String (lo, 1) + "-" + juce::String (hi, 1) + " BPM";
        juce::String s = "Captured " + juce::String (bars, 1) + " bars (" + tempo + ", "
                         + juce::String (capNum.load()) + "/" + juce::String (capDen.load()) + "). Press Analyse.";
        if (jumped) s += " (Playhead moved: capture ends there.)";
        if (k >= (int) tempoMap.size()) s += " WARNING: capture longer than the tempo-map buffer.";
        if (droppedSamples.load() > 0)
        {
            // a gap would shift every later beat against the bar grid: refuse rather than give wrong chords
            state = State::error;
            setStatus ("Capture lost " + juce::String ((double) droppedSamples.load() / sr, 2) + " s of audio (computer too busy). Please capture again.");
            captureFile.deleteFile();
            return;
        }
        setStatus (s);
    }
    if (state == State::analysing && analysisThread && analysisThread->finished)
    {
        const auto msg = analysisThread->message;
        const auto outFile = analysisThread->outFile;
        analysisThread.reset();
        if (msg.isNotEmpty()) { state = State::error; setStatus (msg); return; }
        model.shift = 0;
        const auto err = model.loadResult (juce::JSON::parse (outFile));
        if (err.isNotEmpty()) { state = State::error; setStatus ("Analysis failed: " + err); return; }
        model.variety = variety;
        model.decode (stability);
        state = State::ready;
        setStatus (juce::String ((int) model.bars.size()) + " bars analysed. Click an alternative to choose it (it locks); "
                   "right-click to unlock. Drag chords and bass to instrument tracks at bar 1.");
    }
}

//==============================================================================
void LatmiyaProcessor::getStateInformation (juce::MemoryBlock& dest)
{
    auto* o = new juce::DynamicObject();
    o->setProperty ("model", model.toVar());
    o->setProperty ("stability", stability);
    o->setProperty ("variety", variety);
    const auto text = juce::JSON::toString (juce::var (o), true);
    dest.replaceAll (text.toRawUTF8(), text.getNumBytesAsUTF8());
}

void LatmiyaProcessor::setStateInformation (const void* data, int size)
{
    const auto v = juce::JSON::parse (juce::String::fromUTF8 (static_cast<const char*> (data), size));
    if (! v.isObject()) return;
    stability = v.hasProperty ("stability") ? (float) (double) v["stability"] : 1.0f;
    variety = v.hasProperty ("variety") ? (float) (double) v["variety"] : 0.5f;
    model.fromVar (v["model"]);
    model.variety = variety;
    if (! model.empty() && model.shift != 0)
        model.setShift (0);                              // the bar-shift control was removed: back on Cubase's bar lines
    if (! model.empty())
    {
        model.decode (stability);
        state = State::ready;
        setStatus ("Chords restored from the project (" + juce::String ((int) model.bars.size()) + " bars).");
    }
}

juce::AudioProcessorEditor* LatmiyaProcessor::createEditor() { return new LatmiyaEditor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new LatmiyaProcessor(); }
