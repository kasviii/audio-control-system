# Hand-Controlled Vocal Effects System

A computer vision project that uses hand tracking to control real-time audio effects on a live microphone input.

---

## What This Was Supposed To Be

The inspiration for this project was [jasminesokko's MediaPipe + Ableton setup](https://www.instagram.com/jasminesokko) — where hand position and movement controls professional audio parameters like vocoder mix, tremolo depth, and reverb in real time inside a DAW, creating a performance where the artist's hands become invisible instruments.

The ideal version of this project would:
- Use a professional DAW (Ableton Live / Logic Pro) with a vocoder plugin
- Send MIDI CC values from hand position directly to effect knobs in the DAW
- Have a visual overlay (TouchDesigner) rendering the hand skeleton as an artistic element
- Process a clean vocal signal with studio-quality effects in real time
- Look and sound like a professional live performance tool

---

## What This Actually Is (First Attempt)

This is a first attempt built on a complete free stack with no dedicated GPU, no professional audio gear, and no DAW license.

What it actually does:
- Tracks your hand in real time using your laptop webcam via MediaPipe
- Reads your voice through the laptop's built-in microphone
- Applies three audio effects that change based on hand position:
  - **Clarity/Harmonics** — controlled by hand height (up/down)
  - **Pitch shift** — controlled by hand position left/right
  - **Shimmer** — controlled by how open or closed your hand is
- Displays live effect values and bars on the camera feed

The effects are subtle due to the limitations of laptop audio hardware, built-in microphone quality, and pure Python audio processing latency. It is not studio quality. But it works.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11 | Core language |
| MediaPipe | Hand landmark detection |
| OpenCV | Webcam feed and visual overlay |
| PyAudio | Live microphone input and audio output |
| NumPy | Audio signal processing |
| Librosa | Audio analysis utilities |

---

## How To Run

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```

**2. Run the main script:**
```bash
python vocal_magic.py
```

**3. Controls:**
- Move hand **up/down** → Clarity and harmonics
- Move hand **left/right** → Pitch shift
- **Open/close** hand → Shimmer effect
- Press **Q** to quit

The hand tracking model (`hand_landmarker.task`) will download automatically on first run.

---

## Files

- `vocal_magic.py` — Main project: hand-controlled vocal effects
- `hand_control.py` — MIDI version: sends hand position as MIDI CC to a DAW via loopMIDI

---

## Random Notes

This is a proof of concept. The gap between this and jasminesokko's version is largely hardware and software budget, probably not technical approach, of course that would also need to be modified with the right tools. The underlying pipeline computer vision to audio parameter control is identical. This just runs on a laptop with free tools.
Will make another attempt later. byeee
