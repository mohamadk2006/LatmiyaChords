#pragma once
#include <juce_audio_basics/juce_audio_basics.h>
#include <cmath>

// A soft built-in pad for previewing chords inside the plugin (not for the final sound: the MIDI
// export goes to the producer's own instruments). A few harmonics, slow attack, gentle release.
struct PreviewSound : juce::SynthesiserSound
{
    bool appliesToNote (int) override { return true; }
    bool appliesToChannel (int) override { return true; }
};

class PreviewVoice : public juce::SynthesiserVoice
{
public:
    bool canPlaySound (juce::SynthesiserSound* s) override { return dynamic_cast<PreviewSound*> (s) != nullptr; }

    void startNote (int note, float velocity, juce::SynthesiserSound*, int) override
    {
        freq = juce::MidiMessage::getMidiNoteInHertz (note);
        level = velocity * 0.12f;
        phase = 0.0;
        env.setSampleRate (getSampleRate());
        env.setParameters ({ 0.04f, 0.2f, 0.85f, 0.35f });
        env.noteOn();
    }

    void stopNote (float, bool allowTailOff) override
    {
        if (allowTailOff) env.noteOff();
        else { env.reset(); clearCurrentNote(); }
    }

    void pitchWheelMoved (int) override {}
    void controllerMoved (int, int) override {}

    void renderNextBlock (juce::AudioBuffer<float>& out, int start, int num) override
    {
        if (! isVoiceActive()) return;
        const double inc = juce::MathConstants<double>::twoPi * freq / getSampleRate();
        for (int i = 0; i < num; ++i)
        {
            const float e = env.getNextSample();
            const float x = (float) (std::sin (phase) + 0.35 * std::sin (2.0 * phase) + 0.15 * std::sin (3.0 * phase)) * level * e;
            for (int c = 0; c < out.getNumChannels(); ++c) out.addSample (c, start + i, x);
            phase += inc;
            if (phase > juce::MathConstants<double>::twoPi * 64) phase -= juce::MathConstants<double>::twoPi * 64;
            if (! env.isActive()) { clearCurrentNote(); break; }
        }
    }

private:
    juce::ADSR env;
    double freq = 440.0, phase = 0.0;
    float level = 0.1f;
};
