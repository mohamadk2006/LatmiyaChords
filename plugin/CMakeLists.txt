cmake_minimum_required(VERSION 3.22)
project(LATMIYA_CHORDS VERSION 0.1.0)

add_subdirectory(JUCE)

juce_add_plugin(LatmiyaChords
    COMPANY_NAME "EECE490"
    PLUGIN_MANUFACTURER_CODE Ltmy
    PLUGIN_CODE Ltc1
    FORMATS VST3 Standalone              # Cubase on macOS hosts VST3 only
    PRODUCT_NAME "LatmiyaChords"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    COPY_PLUGIN_AFTER_BUILD TRUE          # installs into ~/Library/Audio/Plug-Ins/VST3
    NEEDS_WEB_BROWSER FALSE
    NEEDS_CURL FALSE)

target_sources(LatmiyaChords PRIVATE
    Source/PluginProcessor.cpp
    Source/PluginEditor.cpp
    Source/ChordModel.cpp)

# the project folder holds the Python helper (src/plugin_helper.py) and the trained model (models/)
get_filename_component(LATMIYA_PROJECT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

target_compile_definitions(LatmiyaChords PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_DISPLAY_SPLASH_SCREEN=0
    LATMIYA_PROJECT_DIR="${LATMIYA_PROJECT_DIR}")

target_link_libraries(LatmiyaChords
    PRIVATE
        juce::juce_audio_utils
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags)

# offline tests (no Cubase needed): cmake -B build -DLATMIYA_TESTS=ON
option(LATMIYA_TESTS "Build the offline host / end-to-end test" OFF)
if(LATMIYA_TESTS)
    juce_add_console_app(LatmiyaHostTest PRODUCT_NAME "LatmiyaHostTest")
    target_sources(LatmiyaHostTest PRIVATE Tests/HostTest.cpp Source/PluginProcessor.cpp Source/PluginEditor.cpp Source/ChordModel.cpp)
    target_compile_definitions(LatmiyaHostTest PRIVATE JUCE_PLUGINHOST_VST3=1 JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0
        JUCE_STANDALONE_APPLICATION=1 JUCE_MODAL_LOOPS_PERMITTED=1 LATMIYA_PROJECT_DIR="${LATMIYA_PROJECT_DIR}")
    target_link_libraries(LatmiyaHostTest PRIVATE juce::juce_audio_utils juce::juce_audio_processors
        PUBLIC juce::juce_recommended_config_flags)
endif()
