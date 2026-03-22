import cv2
import mediapipe as mp
import numpy as np
import pyaudio
import threading
import urllib.request
import os

# ── Download model ───────────────────────────────────────────
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        model_path
    )

# ── Shared hand state ─────────────────────────────────────────
hand_state = {
    "clarity": 0.0,    # hand height — 0=natural, 1=fully ethereal
    "pitch": 0.5,      # hand left/right — 0=lower, 1=higher
    "shimmer": 0.0,    # hand openness — shimmer/sparkle
}

# ── Audio settings ────────────────────────────────────────────
CHUNK = 2048
FORMAT = pyaudio.paFloat32
CHANNELS = 1
RATE = 44100

# ── Pitch shift using phase vocoder ──────────────────────────
def pitch_shift(samples, shift_factor):
    if abs(shift_factor - 1.0) < 0.01:
        return samples
    n = len(samples)
    # Simple resampling-based pitch shift
    indices = np.arange(0, n, shift_factor)
    indices = indices[indices < n].astype(np.float32)
    shifted = np.interp(indices, np.arange(n), samples)
    # Pad or trim to original length
    if len(shifted) < n:
        shifted = np.pad(shifted, (0, n - len(shifted)))
    else:
        shifted = shifted[:n]
    return shifted.astype(np.float32)

# ── Harmonic enhancer (makes voice clear and ethereal) ───────
def enhance_clarity(samples, amount):
    if amount < 0.01:
        return samples
    # Add subtle harmonics — octave above
    harmonic = pitch_shift(samples, 2.0) * amount * 0.3
    # Add fifth above
    fifth = pitch_shift(samples, 1.5) * amount * 0.2
    # Blend
    enhanced = samples + harmonic + fifth
    return enhanced.astype(np.float32)

# ── Shimmer effect (sparkly reverb tail) ─────────────────────
shimmer_buffer = np.zeros(RATE * 3)
shimmer_pos = 0

def apply_shimmer(samples, amount):
    global shimmer_buffer, shimmer_pos
    if amount < 0.01:
        return samples
    output = samples.copy()
    delay = int(0.08 * RATE)
    for i in range(len(samples)):
        buf_idx = (shimmer_pos + i) % len(shimmer_buffer)
        delayed = shimmer_buffer[buf_idx]
        output[i] += delayed * amount * 0.4
        shimmer_buffer[(buf_idx + delay) % len(shimmer_buffer)] = output[i] * 0.6
    shimmer_pos = (shimmer_pos + len(samples)) % len(shimmer_buffer)
    return output.astype(np.float32)

# ── Main audio processing ─────────────────────────────────────
def process_audio(samples):
    # 1. Pitch shift based on hand left/right
    pitch_factor = 0.7 + (hand_state["pitch"] * 0.8)  # range 0.7 to 1.5
    if abs(pitch_factor - 1.0) > 0.02:
        samples = pitch_shift(samples, 1.0 / pitch_factor)

    # 2. Harmonic clarity enhancement
    samples = enhance_clarity(samples, hand_state["clarity"])

    # 3. Shimmer
    samples = apply_shimmer(samples, hand_state["shimmer"])

    # Prevent clipping
    samples = np.clip(samples, -1.0, 1.0)
    return samples

# ── Audio thread ──────────────────────────────────────────────
def audio_thread():
    p = pyaudio.PyAudio()
    stream = p.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        output=True,
        frames_per_buffer=CHUNK
    )
    print("🎤 Audio running! Speak into your mic.")
    while True:
        try:
            data = stream.read(CHUNK, exception_on_overflow=False)
            samples = np.frombuffer(data, dtype=np.float32).copy()
            processed = process_audio(samples)
            stream.write(processed.tobytes())
        except Exception as e:
            print(f"Audio error: {e}")
            break
    stream.stop_stream()
    stream.close()
    p.terminate()

audio = threading.Thread(target=audio_thread, daemon=True)
audio.start()

# ── MediaPipe setup ───────────────────────────────────────────
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

# ── Hand openness calculation ─────────────────────────────────
def get_hand_openness(hand):
    # Distance between wrist and middle fingertip
    wrist = hand[0]
    middle_tip = hand[12]
    dist = np.sqrt((middle_tip.x - wrist.x)**2 + (middle_tip.y - wrist.y)**2)
    # Normalize: closed~0.1, open~0.4
    return np.clip((dist - 0.1) / 0.3, 0.0, 1.0)

# ── Main visual loop ──────────────────────────────────────────
cap = cv2.VideoCapture(0)
print("🖐️  Vocal Magic started!")
print("Hand UP/DOWN   = Clarity/Harmonics")
print("Hand LEFT/RIGHT = Pitch")
print("Open/Close hand = Shimmer")
print("Press Q to quit.")

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            wrist = hand[0]

            hand_state["clarity"] = float(np.clip(1.0 - wrist.y, 0, 1))
            hand_state["pitch"] = float(np.clip(wrist.x, 0, 1))
            hand_state["shimmer"] = float(get_hand_openness(hand))

            # Draw skeleton
            for lm in hand:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (255, 255, 255), -1)

            # Draw effect bars on right side
            bar_x = w - 40
            for i, (name, val, color) in enumerate([
                ("CLARITY", hand_state["clarity"], (0, 255, 200)),
                ("PITCH",   hand_state["pitch"],   (255, 200, 0)),
                ("SHIMMER", hand_state["shimmer"],  (200, 100, 255)),
            ]):
                bx = w - 30 - i * 35
                bar_h = int(val * 150)
                cv2.rectangle(frame, (bx, h-160), (bx+20, h-10), (40,40,40), -1)
                cv2.rectangle(frame, (bx, h-10-bar_h), (bx+20, h-10), color, -1)
                cv2.putText(frame, name[:3], (bx, h-165),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            # Values
            cv2.putText(frame, f"Clarity: {hand_state['clarity']:.2f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,200), 2)
            cv2.putText(frame, f"Pitch:   {hand_state['pitch']:.2f}", (10, 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,200,0), 2)
            cv2.putText(frame, f"Shimmer: {hand_state['shimmer']:.2f}", (10, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,100,255), 2)
        else:
            cv2.putText(frame, "Show your hand!", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Vocal Magic", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()