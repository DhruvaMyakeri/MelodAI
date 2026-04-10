# MelodAI

An offline, rule-based pipeline that converts raw audio into expressive, humanized MIDI performances for a chosen instrument. No cloud APIs. No LLMs. Runs entirely on local CPU or GPU.

---

## What It Does

Given an MP3, MelodAI produces a MIDI file that sounds like a trained musician arranged the song for that instrument — not a mechanical transcription, but a real performance with phrasing, dynamics, and voice leading.

The system applies a layered chain of music theory heuristics sourced from academic literature (Tymoczko, Lerdahl, Huron, Narmour, Todd, Pearce & Wiggins) to make decisions the same way a human arranger would.

---

## Pipeline Overview

```
Input MP3
    |
    v
Stage 0: Vocal Suppression
    Facebook Demucs (htdemucs, --two-stems vocals)
    Strips the vocal track before any pitch extraction begins.
    Outputs: no_vocals.wav
    |
    v
Stage 1: Neural Extraction  [prepare_for_llm.py]
    - Spotify Basic Pitch: neural AMT extracts raw note events (onset, offset, pitch, velocity)
    - Dynamic confidence thresholding per instrument (strict for monophonic, loose for polyphonic)
    - Librosa: chromagram, tempo, MFCC, spectral features extracted over sliding 3s windows
    - PyTorch CNN classifier: per-segment instrument detection using a trained ResNet18
    - Krumhansl-Schmuckler algorithm: detects global key from averaged chromagram (Pearson correlation)
    Outputs: llm_input.json  (notes, features, detected_key per segment)
    |
    v
Stage 2: Arrangement Engine  [expert_arranger.py]
    Gate 0:  Deduplication (set-based hash on onset + pitch)
    Gate 1:  Frequency band filter — hard MIDI range cutoffs per instrument physical limits
    Stage 1: Gap-tying and phrase boundary detection (phrase_start tags on >0.5s rests)
    Stage 2: Velocity-scaled quantization to librosa beat grid
    Stage 3: 50ms temporal clustering into chord events
    Stage 4: V4 Role Assignment Engine
             - Huron (2006): stepwise motion preference, post-leap reversal, melodic arch shaping
             - Narmour (1990): process/reversal two-state machine, registral return pull
             - Pearce & Wiggins (2006): interval probability weighting, surprise suppression
             - Tymoczko (2006): contrary motion preference
    Stage 5: Diatonic voice leading + ruthless chromatic purge (music21 chord analysis)
    Stage 6: Tymoczko voice leading optimizer
             - Minimizes semitone distance across consecutive chord pairs
             - Detects and corrects parallel 5ths and octaves
    Stage 7: Lerdahl tension-aware density budget
             - Per-chord tension score (tritone, leading tone, dominant detection)
             - High tension: budget expands. Low tension: budget contracts.
             - Leading tone (scale degree 7) is never deleted regardless of budget pressure
    Outputs: arranged.json  (notes with roles, phrase tags, hand assignments)
    |
    v
Stage 3: Expressive MIDI  [to_midi.py]
    - Instrument GM patch mapping
    - Todd (1992): phrase-end ritardando (cubic deceleration on last 3-4 notes)
    - Todd (1992): pre-climax timing rush (-6ms toward peak velocity note)
    - Todd (1992): extended phrase-end decay (+0.3s ring-out on final phrase note)
    - Instrument-specific timing micro-offsets (Piano: +-10ms drift, Sitar: +25ms pull-back)
    - Tempo-aware beat accents (beat 1 = +8 velocity, off-beat = -5)
    - Phrase re-attack (+5 velocity boost on phrase_start notes)
    - Role-based acoustic decay (Melody +0.6s, Bass +0.4s, Harmony +0.3s)
    - Humanization jitter (+-10 velocity per note)
    Outputs: output.mid
    |
    v
Stage 4: Synchronized Playback  [play_audio.py]
    Dual pygame.mixer channels: MIDI + original MP3 at ducked volume
    Millisecond-aligned simultaneous playback for A/B comparison
```

---

## Supported Instruments

| Instrument | MIDI Range   | Mode        |
|------------|--------------|-------------|
| Piano      | 21 - 108     | Polyphonic  |
| Guitar     | 40 - 84      | Polyphonic  |
| Sitar      | 50 - 77      | Monophonic  |
| Flute      | 60 - 96      | Monophonic  |
| Violin     | 55 - 103     | Monophonic  |
| Trumpet    | 58 - 94      | Monophonic  |

---

## Installation

```bash
pip install -r requirements.txt
pip install demucs
```

Requires Python 3.10+. Demucs will download the `htdemucs` model weights on first run (~320MB).

---

## Usage

### Full pipeline (recommended)

```bash
python prepare_for_llm.py --audio song.mp3 --output song.json --instrument Piano
python expert_arranger.py --input song.json --audio song.mp3 --output song_arranged.json --instrument Piano
python to_midi.py --input song_arranged.json --output song.mid --instrument Piano
python play_audio.py --input song.mid --backing song.mp3 --vol 0.2
```

### Skip vocal separation (if already separated or no vocals)

```bash
python prepare_for_llm.py --audio song.mp3 --output song.json --instrument Guitar --skip-demucs
```

### Keep the separated stem files

```bash
python prepare_for_llm.py --audio song.mp3 --output song.json --instrument Piano --keep-stems
```

### Reuse an existing extraction for a different instrument

Once `prepare_for_llm.py` has run and produced `song.json`, you can re-arrange for any instrument without re-running Demucs or Basic Pitch:

```bash
python expert_arranger.py --input song.json --audio song.mp3 --output song_guitar.json --instrument Guitar
python to_midi.py --input song_guitar.json --output song_guitar.mid --instrument Guitar
python play_audio.py --input song_guitar.mid --backing song.mp3 --vol 0.2
```

---

## Project Structure

```
MelodAI/
├── prepare_for_llm.py     Stage 0+1: Demucs, Basic Pitch, key detection
├── expert_arranger.py     Stage 2: Full arrangement brain
├── to_midi.py             Stage 3: Expressive MIDI generation
├── play_audio.py          Stage 4: Synchronized playback
├── features.py            Librosa feature extraction suite
├── inference.py           Sliding window PyTorch classifier
├── model.py               CNN model definition (ResNet18)
├── dataset.py             Dataset loader and label mappings
├── train.py               Model training script
├── transcribe.py          Legacy transcription helper
├── to_sheet.py            Sheet music export (MusicXML)
├── player.html            Browser-based MIDI player UI
├── checkpoints/           Trained model weights
├── midi_outputs/          Archived MIDI outputs by version
│   ├── v1/
│   ├── v2/
│   └── v3/
└── requirements.txt
```

---

## Academic References

- Tymoczko, D. (2006). *The Geometry of Music.* — Voice leading minimization, contrary motion, parallel motion correction.
- Lerdahl, F. (2001). *Tonal Pitch Space.* — Tension-relaxation hierarchy, density budget shaping.
- Huron, D. (2006). *Sweet Anticipation.* — Stepwise motion preference, post-leap reversal, melodic arch.
- Narmour, E. (1990). *The Analysis and Cognition of Basic Melodic Structures.* — Implication-realization model.
- Todd, N. (1992). *The Dynamics of Dynamics.* — Phrase-end ritardando, expressive timing.
- Pearce, M. & Wiggins, G. (2006). *Expectation in Melody.* — Interval probability weighting.

---

## Author

Dhruva M
