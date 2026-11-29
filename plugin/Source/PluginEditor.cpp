#include "PluginEditor.h"

namespace
{
    // Palette (ui-ux-pro-max "dark audio" system: minimal / Swiss, one action colour). Text on
    // every surface is at least 4.5:1 (muted text #94A3B8 on cards #1B1B30 is about 6.9:1).
    namespace C
    {
        const juce::Colour bg (0xff0f0f23), panel (0xff15152b), card (0xff1b1b30), cardQuiet (0xff141427),
                           chip (0xff27273b), chipHover (0xff33334d), border (0xff2e2e48),
                           text (0xfff8fafc), muted (0xff94a3b8), accent (0xff22c55e), onAccent (0xff0f172a),
                           lock (0xff818cf8), amber (0xfff59e0b), red (0xffef4444);
    }

    juce::File midiExportFile (bool bass)
    {
        return juce::File::getSpecialLocation (juce::File::tempDirectory)
                   .getChildFile ("LatmiyaChords").getChildFile (bass ? "LatmiyaBass.mid" : "LatmiyaChords.mid");
    }

    juce::Font font (float size, bool bold = false)
    {
        return juce::Font (juce::FontOptions (size, bold ? juce::Font::bold : juce::Font::plain));
    }

    void padlock (juce::Graphics& g, juce::Rectangle<float> r, juce::Colour c)   // small lock glyph
    {
        g.setColour (c);
        auto body = r.removeFromBottom (r.getHeight() * 0.58f);
        g.fillRoundedRectangle (body, 1.5f);
        juce::Path shackle;
        shackle.addCentredArc (body.getCentreX(), body.getY(), body.getWidth() * 0.32f, r.getHeight() * 0.9f,
                               0.0f, -juce::MathConstants<float>::halfPi, juce::MathConstants<float>::halfPi, true);
        g.strokePath (shackle, juce::PathStrokeType (1.4f));
    }

    // A rounded "pill" with a small label and a value, drawn left to right; returns the space used.
    int pill (juce::Graphics& g, int x, int y, int h, const juce::String& label, const juce::String& value,
              juce::Colour valueCol, const juce::String& tag = {})
    {
        const auto lf = font (11.0f), vf = font (13.5f, true), tf = font (10.0f);
        const int lw = juce::GlyphArrangement::getStringWidthInt (lf, label);
        const int vw = juce::GlyphArrangement::getStringWidthInt (vf, value);
        const int tw = tag.isEmpty() ? 0 : juce::GlyphArrangement::getStringWidthInt (tf, tag) + 12;
        const int w = 12 + lw + 8 + vw + (tw > 0 ? 8 + tw : 0) + 12;
        auto r = juce::Rectangle<int> (x, y, w, h);
        g.setColour (C::card);
        g.fillRoundedRectangle (r.toFloat(), h * 0.5f);
        g.setColour (C::border);
        g.drawRoundedRectangle (r.toFloat().reduced (0.5f), h * 0.5f, 1.0f);
        auto t = r.reduced (12, 0);
        g.setColour (C::muted); g.setFont (lf);
        g.drawText (label, t.removeFromLeft (lw), juce::Justification::centredLeft);
        t.removeFromLeft (8);
        g.setColour (valueCol); g.setFont (vf);
        g.drawText (value, t.removeFromLeft (vw), juce::Justification::centredLeft);
        if (tw > 0)
        {
            t.removeFromLeft (8);
            auto tr = t.removeFromLeft (tw).withSizeKeepingCentre (tw, 16);
            g.setColour (C::chip);
            g.fillRoundedRectangle (tr.toFloat(), 8.0f);
            g.setColour (C::muted); g.setFont (tf);
            g.drawText (tag, tr, juce::Justification::centred);
        }
        return w;
    }
}

//==============================================================================
ModernLook::ModernLook()
{
    setColour (juce::ResizableWindow::backgroundColourId, C::bg);
    setColour (juce::TextButton::buttonColourId, C::chip);
    setColour (juce::TextButton::textColourOffId, C::text);
    setColour (juce::TextButton::textColourOnId, C::text);
    setColour (juce::ComboBox::backgroundColourId, C::chip);
    setColour (juce::ComboBox::textColourId, C::text);
    setColour (juce::ComboBox::arrowColourId, C::muted);
    setColour (juce::ComboBox::outlineColourId, C::border);
    setColour (juce::PopupMenu::backgroundColourId, C::card);
    setColour (juce::PopupMenu::textColourId, C::text);
    setColour (juce::PopupMenu::highlightedBackgroundColourId, C::chipHover);
    setColour (juce::PopupMenu::highlightedTextColourId, C::text);
    setColour (juce::Label::textColourId, C::text);
    setColour (juce::ScrollBar::thumbColourId, C::chipHover);
    setColour (juce::TooltipWindow::backgroundColourId, C::card);
    setColour (juce::TooltipWindow::textColourId, C::text);
    setColour (juce::TooltipWindow::outlineColourId, C::border);
}

void ModernLook::drawButtonBackground (juce::Graphics& g, juce::Button& b, const juce::Colour& base, bool over, bool down)
{
    auto r = b.getLocalBounds().toFloat().reduced (0.5f);
    auto c = b.isEnabled() ? base : base.withMultipliedAlpha (0.45f);
    if (b.isEnabled() && (over || down)) c = c.brighter (down ? 0.25f : 0.12f);
    g.setColour (c);
    g.fillRoundedRectangle (r, 6.0f);
    if (b.hasKeyboardFocus (false))                       // visible focus ring for keyboard use
    {
        g.setColour (C::text.withAlpha (0.8f));
        g.drawRoundedRectangle (r.reduced (1.0f), 6.0f, 1.5f);
    }
}

juce::Font ModernLook::getTextButtonFont (juce::TextButton&, int) { return font (13.0f, true); }

void ModernLook::drawLinearSlider (juce::Graphics& g, int x, int y, int w, int h, float pos, float, float,
                                   juce::Slider::SliderStyle, juce::Slider& s)
{
    const float cy = y + h * 0.5f;
    auto track = juce::Rectangle<float> ((float) x, cy - 2.0f, (float) w, 4.0f);
    g.setColour (C::chip);
    g.fillRoundedRectangle (track, 2.0f);
    g.setColour (C::accent.withAlpha (s.isEnabled() ? 0.85f : 0.3f));
    g.fillRoundedRectangle (track.withRight (pos), 2.0f);
    const float r = s.isMouseOverOrDragging() ? 8.0f : 7.0f;
    g.setColour (C::text);
    g.fillEllipse (pos - r, cy - r, 2 * r, 2 * r);
}

void ModernLook::drawToggleButton (juce::Graphics& g, juce::ToggleButton& b, bool over, bool)
{
    auto r = b.getLocalBounds();
    auto sw = r.removeFromLeft (30).withSizeKeepingCentre (30, 16).toFloat();     // switch, then the label
    const bool on = b.getToggleState();
    g.setColour ((on ? C::accent : C::chip).withMultipliedAlpha (b.isEnabled() ? 1.0f : 0.45f));
    g.fillRoundedRectangle (sw, 8.0f);
    if (over && b.isEnabled()) { g.setColour (C::text.withAlpha (0.08f)); g.fillRoundedRectangle (sw, 8.0f); }
    const float d = 12.0f;
    g.setColour (on ? C::onAccent : C::muted);
    g.fillEllipse (on ? sw.getRight() - d - 2 : sw.getX() + 2, sw.getCentreY() - d / 2, d, d);
    r.removeFromLeft (8);
    g.setColour (b.isEnabled() ? C::text : C::muted);
    g.setFont (font (13.0f));
    g.drawText (b.getButtonText(), r, juce::Justification::centredLeft);
}

void ModernLook::drawComboBox (juce::Graphics& g, int w, int h, bool, int, int, int, int, juce::ComboBox& box)
{
    auto r = juce::Rectangle<float> (0, 0, (float) w, (float) h).reduced (0.5f);
    g.setColour (box.isMouseOver (true) ? C::chipHover : C::chip);
    g.fillRoundedRectangle (r, 6.0f);
    juce::Path arrow;                                      // chevron
    const float ax = w - 16.0f, ay = h * 0.5f;
    arrow.startNewSubPath (ax - 4, ay - 2); arrow.lineTo (ax, ay + 2); arrow.lineTo (ax + 4, ay - 2);
    g.setColour (C::muted);
    g.strokePath (arrow, juce::PathStrokeType (1.5f));
}

juce::Font ModernLook::getComboBoxFont (juce::ComboBox&) { return font (13.0f); }

void ModernLook::positionComboBoxText (juce::ComboBox& box, juce::Label& l)
{
    l.setBounds (8, 0, box.getWidth() - 28, box.getHeight());
    l.setFont (getComboBoxFont (box));
}

//==============================================================================
void SongInfo::paint (juce::Graphics& g)
{
    auto& m = proc.model;
    const int h = 28, y = (getHeight() - h) / 2;
    if (m.empty())
    {
        g.setColour (C::muted);
        g.setFont (font (13.0f));
        g.drawText ("Capture the vocal while Cubase plays, then Analyse.", getLocalBounds(), juce::Justification::centredLeft);
        return;
    }
    int x = 0;
    const bool known = m.maqamName.isNotEmpty() && m.maqamName != "unclear";
    const auto mq = m.maqamName.isEmpty() ? juce::String ("not analysed") : known ? m.maqamName + " on " + m.tonicName
                                                                                  : juce::String ("unclear");
    x += pill (g, x, y, h, "Maqam", mq, known ? C::text : C::muted, "estimate") + 8;
    if (m.homeChord.isNotEmpty() && x + 150 < getWidth())
        x += pill (g, x, y, h, "Home chord", m.homeChord, C::text) + 8;
    juce::String tempo = juce::String (juce::roundToInt (m.tempoMin));
    if (juce::roundToInt (m.tempoMax) != juce::roundToInt (m.tempoMin)) tempo << juce::String::fromUTF8 ("\xe2\x80\x93") << juce::roundToInt (m.tempoMax);
    if (x + 190 < getWidth())
        pill (g, x, y, h, juce::String ((int) m.bars.size()) + " bars", juce::String (m.num) + "/" + juce::String (m.den)
                                                                       + "  " + tempo + " BPM", C::text);
}

//==============================================================================
int BarLane::partAt (int y) const
{
    y -= pad;
    if (y < headH + chordH) return 0;
    const int k = (y - headH - chordH) / altH;
    return k >= 0 && k < 2 ? k + 1 : -1;
}

void BarLane::paint (juce::Graphics& g)
{
    g.fillAll (C::bg);
    auto& m = proc.model;
    if (m.empty())
    {
        g.setColour (C::muted);
        g.setFont (font (14.0f));
        g.drawText ("No chords yet", getLocalBounds(), juce::Justification::centred);
        return;
    }
    const auto check = m.checkFirst (3);                              // least sure bars: listen to these first
    for (int b = 0; b < (int) m.bars.size(); ++b)
    {
        auto r = juce::Rectangle<int> (b * cellW, 0, cellW, cellH).reduced (pad);
        const bool quiet = m.bars[(size_t) b].voiced < 0.2;          // almost nothing sung: low evidence
        const bool locked = m.locked[(size_t) b] >= 0;
        const bool isCheck = std::find (check.begin(), check.end(), b) != check.end();
        g.setColour (quiet ? C::cardQuiet : C::card);
        g.fillRoundedRectangle (r.toFloat(), 8.0f);
        if (locked || isCheck)
        {
            g.setColour (locked ? C::lock : C::amber.withAlpha (0.7f));
            g.drawRoundedRectangle (r.toFloat().reduced (0.75f), 8.0f, 1.5f);
        }

        auto head = r.removeFromTop (headH).reduced (8, 0).withTrimmedTop (4);
        g.setColour (C::muted);
        g.setFont (font (11.0f));
        g.drawText (m.position (b), head, juce::Justification::centredLeft);
        if (locked)
            padlock (g, head.removeFromRight (10).withSizeKeepingCentre (9, 11).toFloat(), C::lock);
        else if (isCheck)
        {
            g.setColour (C::amber);
            g.setFont (font (10.0f, true));
            g.drawText ("CHECK", head, juce::Justification::centredRight);
        }

        // chosen chord: a change from the previous bar is bright, a repeat is muted
        const int c = m.path[(size_t) b];
        const bool change = b == 0 || m.path[(size_t) b - 1] != c;
        auto main = r.removeFromTop (chordH);
        if (hoverBar == b && hoverPart == 0)
        {
            g.setColour (C::text.withAlpha (0.05f));
            g.fillRoundedRectangle (main.reduced (4, 2).toFloat(), 6.0f);
        }
        g.setColour (locked ? C::lock : change ? C::text : C::muted);
        g.setFont (font (22.0f, true));
        g.drawText (m.names[c], main, juce::Justification::centred);

        for (int k = 0; k < 2; ++k)                                     // alternatives as chips
        {
            auto a = r.removeFromTop (altH).reduced (8, 3);
            const bool hov = hoverBar == b && hoverPart == k + 1;
            g.setColour (hov ? C::chipHover : C::chip);
            g.fillRoundedRectangle (a.toFloat(), 6.0f);
            if (hov) { g.setColour (C::accent); g.drawRoundedRectangle (a.toFloat().reduced (0.5f), 6.0f, 1.0f); }
            g.setColour (hov ? C::text : C::muted.brighter (0.25f));
            g.setFont (font (13.0f));
            g.drawText (m.names[m.alternative (b, k)], a, juce::Justification::centred);
        }
        if (quiet)
        {
            g.setColour (C::muted);
            g.setFont (font (10.0f));
            g.drawText ("no voice", r, juce::Justification::centred);
        }
    }
}

void BarLane::mouseMove (const juce::MouseEvent& e)
{
    const int b = proc.model.empty() ? -1 : e.x / cellW, p = b < 0 ? -1 : partAt (e.y);
    if (b != hoverBar || p != hoverPart) { hoverBar = b; hoverPart = p; repaint(); }
}

void BarLane::mouseDown (const juce::MouseEvent& e)
{
    auto& m = proc.model;
    const int b = e.x / cellW;
    if (m.empty() || b < 0 || b >= (int) m.bars.size()) return;
    if (e.mods.isPopupMenu()) { proc.lockBar (b, -1); return; }          // right-click: unlock
    const int part = partAt (e.y);
    if (part == 0)                                                      // the chosen chord: hear it, lock / unlock it
    {
        proc.preview (m.path[(size_t) b]);
        proc.lockBar (b, m.locked[(size_t) b] >= 0 ? -1 : m.path[(size_t) b]);
    }
    else if (part > 0)
    {
        const int c = m.alternative (b, part - 1);
        proc.preview (c);                                               // hear the alternative as it is chosen
        proc.lockBar (b, c);
    }
}

//==============================================================================
void MidiDragSource::paint (juce::Graphics& g)
{
    const bool ok = ! proc.model.empty();
    auto r = getLocalBounds().toFloat().reduced (0.5f);
    // outlined, so the solid green stays reserved for Capture (one primary action per window)
    g.setColour (ok && isMouseOver() ? C::accent.withAlpha (0.14f) : C::chip.withAlpha (ok ? 0.0f : 1.0f));
    g.fillRoundedRectangle (r, 6.0f);
    if (ok) { g.setColour (C::accent); g.drawRoundedRectangle (r.reduced (0.75f), 6.0f, 1.5f); }
    const auto ink = ok ? C::accent : C::muted;
    auto t = getLocalBounds().reduced (10, 0);
    juce::Path grip;                                                   // drag handle: 2 x 3 dots
    const float gx = (float) t.getX(), gy = getHeight() * 0.5f;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 2; ++j)
            grip.addEllipse (gx + j * 4.0f, gy - 5.0f + i * 4.0f, 2.0f, 2.0f);
    g.setColour (ink);
    g.fillPath (grip);
    t.removeFromLeft (14);
    g.setFont (font (13.0f, true));
    g.drawText (bass ? "Bass" : "Chords", t, juce::Justification::centredLeft);
}

void MidiDragSource::mouseDrag (const juce::MouseEvent& e)
{
    if (dragging || proc.model.empty() || e.getDistanceFromDragStart() < 6) return;
    const auto f = midiExportFile (bass);
    f.getParentDirectory().createDirectory();
    if (bass ? proc.model.writeBassMidi (f) : proc.model.writeMidi (f))
    {
        dragging = true;
        juce::DragAndDropContainer::performExternalDragDropOfFiles ({ f.getFullPathName() }, false, this,
                                                                   [this] { dragging = false; });
    }
}

//==============================================================================
LatmiyaEditor::LatmiyaEditor (LatmiyaProcessor& p) : AudioProcessorEditor (&p), proc (p)
{
    setLookAndFeel (&look);
    for (auto* b : { &captureButton, &analyseButton, &saveButton, &unlockButton, &undoButton })
        addAndMakeVisible (b);
    undoButton.onClick = [this] { proc.undo(); };
    playAlong.setTooltip ("Hear the chosen chords (soft pad + bass) with the song while Cubase plays. Turn off before exporting.");
    playAlong.setToggleState (proc.playAlong.load(), juce::dontSendNotification);
    playAlong.onClick = [this] { proc.playAlong = playAlong.getToggleState(); };
    addAndMakeVisible (playAlong);
    newModel.setTooltip ("A/B listening test: the previous model (723 training songs). Off = the current model "
                         "(2,034 training songs, +2.8 points in cross-validation). Press Analyse again after switching.");
    newModel.setToggleState (proc.useNewModel.load(), juce::dontSendNotification);
    newModel.onClick = [this]
    {
        proc.useNewModel = newModel.getToggleState();
        status.setText (juce::String ("Press Analyse to hear the ") + (proc.useNewModel ? "previous" : "current")
                        + " model (this clears locked bars).", juce::dontSendNotification);
    };
    addAndMakeVisible (newModel);
    voicingBox.addItem ("Triad (3 notes)", 1);
    voicingBox.addItem ("Full (5 notes)", 2);
    voicingBox.addItem ("Spread (5 notes)", 3);
    voicingBox.setTooltip ("How the exported chords are voiced. Full and Spread include a low root (C2-B2).");
    smoothVL.setTooltip ("Voice-leading: choose inversions so the notes move as little as possible between chords");
    auto sync = [this] { proc.setVoicing (voicingBox.getSelectedId() - 1, smoothVL.getToggleState()); };
    voicingBox.onChange = sync;
    smoothVL.onClick = sync;
    addAndMakeVisible (voicingBox);
    addAndMakeVisible (smoothVL);
    saveButton.setTooltip ("Save the chords as a MIDI file");
    unlockButton.setTooltip ("Clear every chord you locked");
    drag.setTooltip ("Drag the chords onto an instrument track at bar 1");
    bassDrag.setTooltip ("Drag the bass line onto an instrument track at bar 1");
    info.setTooltip ("Maqam and tonic are a rule-of-thumb estimate from the sung notes and the home chord "
                     "(agreed with hand notes on 6 of 10 songs).");

    captureButton.onClick = [this]
    {
        const auto st = proc.getState();
        if (st == LatmiyaProcessor::State::armed || st == LatmiyaProcessor::State::recording) proc.stopCapture();
        else proc.arm();
        refresh();
    };
    analyseButton.onClick = [this] { proc.analyse(); refresh(); };
    unlockButton.onClick = [this]
    {
        for (size_t b = 0; b < proc.model.locked.size(); ++b) proc.model.locked[b] = -1;
        proc.setStability (proc.getStability());
    };
    saveButton.onClick = [this]
    {
        chooser = std::make_unique<juce::FileChooser> ("Save chords as MIDI",
            juce::File::getSpecialLocation (juce::File::userDesktopDirectory).getChildFile ("LatmiyaChords.mid"), "*.mid");
        chooser->launchAsync (juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles,
                              [this] (const juce::FileChooser& fc)
                              {
                                  const auto f = fc.getResult();
                                  if (f != juce::File()) proc.model.writeMidi (f.withFileExtension ("mid"));
                              });
    };

    for (auto* s : { &stability, &variety })
    {
        s->setSliderStyle (juce::Slider::LinearHorizontal);
        s->setTextBoxStyle (juce::Slider::NoTextBox, false, 0, 0);
        addAndMakeVisible (s);
    }
    stability.setRange (0.0, 4.0, 0.01);
    stability.setSkewFactorFromMidPoint (1.0);         // 1 = the weight chosen on the validation reciters
    stability.setValue (proc.getStability(), juce::dontSendNotification);
    stability.setDoubleClickReturnValue (true, 1.0);
    stability.onValueChange = [this] { proc.setStability ((float) stability.getValue()); };
    stability.setTooltip ("How often the chord changes. Double-click to reset.");
    variety.setRange (0.0, 1.0, 0.01);                 // 0.5 = chosen on the validation reciters; 1 = too many chords
    variety.setValue (proc.getVariety(), juce::dontSendNotification);
    variety.setDoubleClickReturnValue (true, 0.5);
    variety.onValueChange = [this] { proc.setVariety ((float) variety.getValue()); };
    variety.setTooltip ("How many different chords the song uses. Double-click to reset.");
    for (auto* l : { &stabilityLabel, &varietyLabel, &voicingLabel })
    {
        l->setFont (font (12.0f, true));
        l->setColour (juce::Label::textColourId, C::text);
        addAndMakeVisible (l);
    }
    for (auto* l : { &busyL, &steadyL, &fewL, &manyL })
    {
        l->setFont (font (11.0f));
        l->setColour (juce::Label::textColourId, C::muted);
        l->setJustificationType (l == &busyL || l == &fewL ? juce::Justification::centredRight : juce::Justification::centredLeft);
        addAndMakeVisible (l);
    }

    status.setFont (font (12.0f));
    status.setColour (juce::Label::textColourId, C::muted);
    status.setJustificationType (juce::Justification::centredLeft);
    addAndMakeVisible (status);
    addAndMakeVisible (info);
    addAndMakeVisible (drag);
    addAndMakeVisible (bassDrag);

    viewport.setViewedComponent (&lane, false);
    viewport.setScrollBarsShown (false, true);
    viewport.setScrollBarThickness (8);
    addAndMakeVisible (viewport);

    setResizable (true, true);
    setResizeLimits (1240, 300, 2400, 460);
    setSize (1260, 300);
    startTimerHz (10);
    refresh();
}

LatmiyaEditor::~LatmiyaEditor() { setLookAndFeel (nullptr); }

void LatmiyaEditor::paint (juce::Graphics& g)
{
    g.fillAll (C::bg);
    auto r = getLocalBounds();
    g.setColour (C::panel);
    g.fillRect (r.removeFromTop (100));                                // header + controls band
    g.setColour (C::border);
    g.drawHorizontalLine (100, 0.0f, (float) getWidth());
    g.drawHorizontalLine (getHeight() - 24, 0.0f, (float) getWidth());
    g.drawHorizontalLine (54, 16.0f, (float) getWidth() - 16.0f);
}

void LatmiyaEditor::resized()
{
    auto r = getLocalBounds();
    // row 1: actions, song summary, export
    auto top = r.removeFromTop (54).reduced (16, 11);
    captureButton.setBounds (top.removeFromLeft (112)); top.removeFromLeft (8);
    analyseButton.setBounds (top.removeFromLeft (92)); top.removeFromLeft (20);
    bassDrag.setBounds (top.removeFromRight (80)); top.removeFromRight (8);
    drag.setBounds (top.removeFromRight (92)); top.removeFromRight (8);
    saveButton.setBounds (top.removeFromRight (96)); top.removeFromRight (20);
    info.setBounds (top);
    // row 2: sliders, voicing, toggles, edit
    auto row = r.removeFromTop (46).reduced (16, 9);
    auto sliderGroup = [&] (juce::Label& name, juce::Label& lo, juce::Slider& s, juce::Label& hi)
    {
        name.setBounds (row.removeFromLeft (56));
        lo.setBounds (row.removeFromLeft (34)); row.removeFromLeft (6);
        s.setBounds (row.removeFromLeft (100)); row.removeFromLeft (6);
        hi.setBounds (row.removeFromLeft (44)); row.removeFromLeft (12);
    };
    sliderGroup (stabilityLabel, busyL, stability, steadyL);
    sliderGroup (varietyLabel, fewL, variety, manyL);
    unlockButton.setBounds (row.removeFromRight (90)); row.removeFromRight (8);
    undoButton.setBounds (row.removeFromRight (64)); row.removeFromRight (20);
    voicingLabel.setBounds (row.removeFromLeft (52));
    voicingBox.setBounds (row.removeFromLeft (128)); row.removeFromLeft (14);
    smoothVL.setBounds (row.removeFromLeft (84)); row.removeFromLeft (8);
    playAlong.setBounds (row.removeFromLeft (104)); row.removeFromLeft (8);
    newModel.setBounds (row.removeFromLeft (112));
    // footer status, lane
    status.setBounds (r.removeFromBottom (24).reduced (16, 0));
    viewport.setBounds (r.reduced (13, 10));
    lane.updateSize();
}

void LatmiyaEditor::refresh()
{
    using S = LatmiyaProcessor::State;
    const auto st = proc.getState();
    captureButton.setButtonText (st == S::armed ? "Cancel" : st == S::recording ? "Stop" : "Capture");
    const auto capCol = st == S::recording ? C::red : st == S::armed ? C::amber : C::accent;
    captureButton.setColour (juce::TextButton::buttonColourId, capCol);
    captureButton.setColour (juce::TextButton::textColourOffId, st == S::recording ? C::text : C::onAccent);
    analyseButton.setEnabled (st == S::captured || st == S::ready || st == S::error);
    const bool have = ! proc.model.empty();
    saveButton.setEnabled (have); unlockButton.setEnabled (have);
    undoButton.setEnabled (proc.canUndo());
    playAlong.setEnabled (have);
    voicingBox.setSelectedId (proc.model.voicing + 1, juce::dontSendNotification);
    smoothVL.setToggleState (proc.model.smooth, juce::dontSendNotification);
    status.setText (proc.getStatus(), juce::dontSendNotification);
    status.setColour (juce::Label::textColourId, st == S::error ? C::red : C::muted);
    lane.updateSize();
    lane.repaint(); drag.repaint(); bassDrag.repaint(); info.repaint();
}

void LatmiyaEditor::timerCallback()
{
    const int v = proc.modelVersion.load();
    if (v != seenVersion || proc.getState() != lastState)
    {
        seenVersion = v; lastState = proc.getState();
        refresh();
    }
}
