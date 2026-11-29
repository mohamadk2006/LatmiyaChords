#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include "ChordModel.h"
#include "PreviewSynth.h"

// Insert effect for the vocal track. Audio passes through untouched.
// Capture: while armed and the transport plays, the vocal is written to a WAV together with
// Cubase's tempo, time signature and bar position. Analyse: the Python helper turns the capture
// into per-bar chord scores; decoding and editing then happen here, instantly.
class LatmiyaProcessor : public juce::AudioProcessor, private juce::Timer
{
public:
    enum class State { idle, armed, recording, captured, analysing, ready, error };

    LatmiyaProcessor();
    ~LatmiyaProcessor() override;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}
    bool isBusesLayoutSupported (const BusesLayout&) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "LatmiyaChords"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 2.0; }      // preview release
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock&) override;
    void setStateInformation (const void*, int) override;

    // message thread
    void arm();                 // start waiting for playback
    void stopCapture();         // stop recording now (also happens when playback stops)
    void analyse();
    void setStability (float s) { stability = s; model.decode (stability); modelChanged(); }
    void setVariety (float v) { variety = v; model.variety = v; model.decode (stability); modelChanged(); }
    float getVariety() const { return variety; }
    void lockBar (int bar, int chord);        // chord -1 = unlock
    void shiftBars (int delta);               // move the bar grid by whole beats (internal; no UI)
    void applyToRepeats();                    // copy the selected bar's chord to its unlocked repeats
    void undo();                              // undo the last lock / apply
    bool canUndo() const { return ! undoLocks.empty(); }
    int getSelectedBar() const { return selectedBar; }
    std::vector<int> pendingRepeats() const;  // unlocked repeats of the selected bar
    void preview (int chord) { pendingPreview = chord; }    // play a chord now (message thread)
    void setVoicing (int v, bool smoothVL) { model.voicing = v; model.smooth = smoothVL; modelChanged(); }
    std::atomic<bool> playAlong { false };
    std::atomic<bool> useNewModel { false };  // A/B test (29 Nov): true = previous model gcev3 (723 songs); false = current gcev5 (2,034 songs)    // play the chosen chords with the song during playback
    State getState() const { return state.load(); }
    juce::String getStatus() const { return status; }
    float getStability() const { return stability; }
    ChordModel model;           // message thread only
    std::atomic<int> modelVersion { 0 };

private:
    void timerCallback() override;
    void captureBlock (juce::AudioBuffer<float>&, const juce::Optional<juce::AudioPlayHead::PositionInfo>&);
    void previewBlock (juce::AudioBuffer<float>&, const juce::Optional<juce::AudioPlayHead::PositionInfo>&);
    void modelChanged();                      // decoded chords changed: republish the play-along schedule
    void saveUndo() { undoLocks = model.locked; }
    void finishCapture();
    void setStatus (const juce::String& s) { status = s; modelChanged(); }

    std::atomic<State> state { State::idle };
    juce::String status { "Press Capture, then play the song from the start." };
    float stability = 1.0f;
    float variety = 0.5f;                     // chord variety (ChordModel::variety), chosen on validation

    // capture (audio thread writes, message thread owns)
    juce::TimeSliceThread writerThread { "LatmiyaChords capture" };
    std::unique_ptr<juce::AudioFormatWriter::ThreadedWriter> writer;
    juce::SpinLock writerLock;
    juce::AudioBuffer<float> mono;
    double sr = 44100.0;
    juce::File captureDir, captureFile;
    std::atomic<double> startPpq { 0 }, endPpq { 0 }, expectedPpq { 0 }, capBpm { 120 }, barPpq { 0 };
    std::atomic<int> capNum { 4 }, capDen { 4 };
    std::atomic<bool> jumped { false };
    std::atomic<juce::int64> samplesCaptured { 0 };
    std::vector<std::pair<double, double>> tempoMap = std::vector<std::pair<double, double>> (1 << 19);  // (seconds, ppq) per block, preallocated
    std::atomic<int> mapCount { 0 };
    std::atomic<juce::int64> droppedSamples { 0 };

    // editing
    int selectedBar = -1;
    std::vector<int> undoLocks;

    // preview synth (audio thread), fed from the message thread
    juce::Synthesiser synth;
    juce::AudioBuffer<float> previewBuf;
    std::atomic<int> pendingPreview { -1 };
    int previewLeft = 0, alongChord = -1;
    std::array<int, 8> sounding { -1, -1, -1, -1, -1, -1, -1, -1 };
    std::array<std::array<int, 8>, 24> previewNotes {};    // per chord: voiced notes (-1 = unused), built on the message thread
    juce::SpinLock scheduleLock;
    std::vector<std::pair<double, int>> schedule;       // (bar start ppq, chord)

    // analysis
    class AnalysisThread;
    std::unique_ptr<AnalysisThread> analysisThread;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (LatmiyaProcessor)
};
