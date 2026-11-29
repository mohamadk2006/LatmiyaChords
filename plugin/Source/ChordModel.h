#pragma once
#include <juce_core/juce_core.h>
#include <juce_audio_basics/juce_audio_basics.h>
#include <array>
#include <vector>

// Result of the Python analysis plus the user's edits, and the decoding that turns them into chords.
// The analysis is per beat; bars are built here from the beats, so the bar grid can be shifted
// by whole beats without analysing again.
struct ChordModel
{
    struct Bar { double startPpq = 0, endPpq = 0, voiced = 0; int firstBeat = 0, numBeats = 0; };

    juce::StringArray names;                         // 24 chord names, class 2r = major, 2r+1 = minor
    std::vector<double> beatPpq;                     // start of each beat (quarter notes from project start)
    std::vector<float> beatVoiced;
    std::vector<std::array<float, 24>> beatLogp;     // per beat: log-probability of each chord
    std::vector<std::array<float, 24>> beatHist;     // per beat: vocal pitch-class histogram (for repeats)
    int repWindow = 2, repGap = 4;                   // repeats: context of +-repWindow bars, >= repGap bars apart
    float repThreshold = 0.8f;                       // cosine similarity (chosen on train+val: same chord 78%, test 90%)
    std::array<std::array<float, 24>, 24> transition {};
    float lambda = 0.25f;                            // calibrated progression weight
    // Chord variety: each bar's score is emission - variety * songPrior, where songPrior is the log of
    // the song's mean chord probability over all beats, so a higher variety pushes bars away from the
    // song's dominant chords (src/variety.py: 0 = 4.1-4.6 distinct chords per song, 0.5 = 4.9-5.9,
    // labels 5.8; bar accuracy val 46.8 -> 47.2%, test 49.6 -> 48.8%; 1.0 gives 12+ chords, 41-44%).
    float variety = 0.5f;
    std::array<float, 24> songPrior {};
    double beatLen = 1.0, tempoMin = 0, tempoMax = 0;
    int num = 4, den = 4;
    int shift = 0;                                   // bar grid moved by this many beats (0..num-1)
    // Whole-song estimate shown in the header (src/maqam.py; a rule of thumb, not a trained model)
    juce::String maqamName, tonicName, homeChord;
    float maqamConf = 0.0f;

    std::vector<Bar> bars;                           // derived from beats and shift
    std::vector<std::array<float, 24>> emission;     // per bar: mean beat log-probability
    std::vector<int> locked;                         // per bar: -1 = free, else the chord the user chose
    std::vector<int> path;                           // decoded chord per bar
    std::vector<std::vector<float>> barContext;      // per bar: normalised melody context (derived)

    bool empty() const { return bars.empty(); }

    // Score of chord c in bar b used for decoding, alternatives and the check tags (variety applied).
    float score (size_t b, int c) const { return emission[b][(size_t) c] - variety * songPrior[(size_t) c]; }

    // Parses plugin_helper.py output. Returns an error message, or empty on success.
    juce::String loadResult (const juce::var& json);

    // Regroups beats into bars starting `beats` beats after Cubase's bar lines. Clears locks.
    void setShift (int beats);

    // Viterbi over bars: emission + lam * transition, locked bars forced. stability scales lambda.
    void decode (float stability);

    // The chord with rank k for bar b among the non-chosen chords (k = 0: best alternative).
    int alternative (int bar, int k) const;

    // The n unlocked bars the model is least sure about (smallest gap between its two best chords,
    // most uncertain first): checking these first fixed more bars per check than going left to right
    // (src/active_sim.py: 54.7% vs 52.0% of bars right after 20 checks, test reciters).
    std::vector<int> checkFirst (int n) const;

    // Bars whose melody context repeats this bar's (most similar first).
    std::vector<int> repeatsOf (int bar) const;

    // Cubase position of a bar start, e.g. "12" or "12.3" (bar.beat) when shifted.
    juce::String position (int bar) const;

    // Voicing of the exported chords (does not change which chord): saved with the project.
    enum Voicing { triad = 0, full = 1, spread = 2 };
    int voicing = full;
    bool smooth = true;                              // voice-leading: inversions that move the least

    // MIDI notes for one chord. Triad: 3 notes, close position. Full: low root + triad + the
    // triad's lowest note an octave up (5). Spread: low root + fifth + open triad (5).
    // prevUpper: the previous chord's upper triad (for smooth voice-leading), or nullptr for root
    // position; upperOut receives this chord's upper triad.
    static std::vector<int> voice (int chord, int voicingType, const std::vector<int>* prevUpper,
                                   std::vector<int>* upperOut = nullptr);

    // Merged chord regions written as a type-1 MIDI file; time 0 = project start (bar 1).
    bool writeMidi (const juce::File& file) const;

    // Bass line on the chord roots (C2-B2), one held note per chord (in real tracks with a bass
    // part, the bass is on the labelled chord's root on ~90% of beats).
    bool writeBassMidi (const juce::File& file) const;

    // Persisted with the Cubase project.
    juce::var toVar() const;
    void fromVar (const juce::var& v);

private:
    void rebuildBars();
};
