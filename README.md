# ViolaIR

Tools for measuring and extracting viola/violin impulse responses.

## Usage

1. Install a pickup on the viola/violin and set up a microphone. Record both to separate tracks.
2. Play a slow, even glissando from the start to the end of the fretboard (try differents strings to find what gives the best result in the end).
3. Crop and save the recordings to WAV-files (48 kHz, 24 bit).
4. Run `python ./violair.py PICKUP.wav MIC.wav -o IR.wav` to generate the impulse response.
