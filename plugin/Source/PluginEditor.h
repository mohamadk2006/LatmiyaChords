#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include "PluginProcessor.h"

// Flat dark look (25 Nov redesign): one green action colour, indigo for locked bars, amber for
// "check" bars; thin sliders, switch-style toggles, rounded flat buttons.
class ModernLook : public juce::LookAndFeel_V4
{
public:
    ModernLook();
    void drawButtonBackground (juce::Graphics&, juce::Button&, const juce::Colour&, bool, bool) override;
    juce::Font getTextButtonFont (juce::TextButton&, int) override;
    void drawLinearSlider (juce::Graphics&, int, int, int, int, float, float, float,
                           juce::Slider::SliderStyle, juce::Slider&) override;
    void drawToggleButton (juce::Graphics&, juce::ToggleButton&, bool, bool) override;
    void drawComboBox (juce::Graphics&, int, int, bool, int, int, int, int, juce::ComboBox&) override;
    juce::Font getComboBoxFont (juce::ComboBox&) override;
    void positionComboBoxText (juce::ComboBox&, juce::Label&) override;
};

// Song summary in the header: maqam and tonic estimate, home chord, bars, metre and tempo.
class SongInfo : public juce::Component, public juce::SettableTooltipClient
{
public:
    explicit SongInfo (LatmiyaProcessor& p) : proc (p) {}
    void paint (juce::Graphics&) override;

private:
    LatmiyaProcessor& proc;
};

// One card per bar: bar number, the chosen chord, and two alternatives to click.
class BarLane : public juce::Component
{
public:
    explicit BarLane (LatmiyaProcessor& p) : proc (p) {}
    static constexpr int cellW = 84, pad = 3, headH = 22, chordH = 44, altH = 28, footH = 16;
    static constexpr int cellH = pad * 2 + headH + chordH + 2 * altH + footH;
    void paint (juce::Graphics&) override;
    void mouseDown (const juce::MouseEvent&) override;
    void mouseMove (const juce::MouseEvent&) override;
    void mouseExit (const juce::MouseEvent&) override { hoverBar = hoverPart = -1; repaint(); }
    void updateSize() { setSize (juce::jmax (1, (int) proc.model.bars.size()) * cellW, cellH); }

private:
    int partAt (int y) const;                 // 0 = chosen chord, 1 / 2 = alternatives, -1 = none
    LatmiyaProcessor& proc;
    int hoverBar = -1, hoverPart = -1;
};

// Drag source: writes the MIDI file and starts an OS drag, so it can be dropped on a Cubase track.
class MidiDragSource : public juce::Component, public juce::SettableTooltipClient
{
public:
    MidiDragSource (LatmiyaProcessor& p, bool forBass) : proc (p), bass (forBass) {}
    void paint (juce::Graphics&) override;
    void mouseDrag (const juce::MouseEvent&) override;
    void mouseUp (const juce::MouseEvent&) override { dragging = false; }
    void mouseEnter (const juce::MouseEvent&) override { repaint(); }
    void mouseExit (const juce::MouseEvent&) override { repaint(); }

private:
    LatmiyaProcessor& proc;
    bool bass = false, dragging = false;
};

class LatmiyaEditor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit LatmiyaEditor (LatmiyaProcessor&);
    ~LatmiyaEditor() override;
    void paint (juce::Graphics&) override;
    void resized() override;

private:
    void timerCallback() override;
    void refresh();

    LatmiyaProcessor& proc;
    ModernLook look;
    juce::TooltipWindow tooltips { this, 600 };
    juce::TextButton captureButton { "Capture" }, analyseButton { "Analyse" }, saveButton { "Save MIDI" },
                     unlockButton { "Unlock all" }, undoButton { "Undo" };
    juce::ToggleButton playAlong { "Play along" }, smoothVL { "Smooth" }, newModel { "Previous model" };
    juce::ComboBox voicingBox;
    juce::Slider stability, variety;
    juce::Label stabilityLabel { {}, "Changes" }, varietyLabel { {}, "Variety" }, voicingLabel { {}, "Voicing" },
                busyL { {}, "busy" }, steadyL { {}, "steady" }, fewL { {}, "few" }, manyL { {}, "many" }, status;
    SongInfo info { proc };
    MidiDragSource drag { proc, false }, bassDrag { proc, true };
    juce::Viewport viewport;
    BarLane lane { proc };
    std::unique_ptr<juce::FileChooser> chooser;
    int seenVersion = -1;
    LatmiyaProcessor::State lastState = LatmiyaProcessor::State::idle;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (LatmiyaEditor)
};
