import cv2
import mediapipe as mp
import mido
import urllib.request
import os

# ── Download model (one time only) ──────────────────────────
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        model_path
    )

# ── MediaPipe setup ──────────────────────────────────────────
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

# ── MIDI setup ───────────────────────────────────────────────
print("\nAvailable MIDI ports:")
print(mido.get_output_names())

# Connect to loopMIDI
port_name = None
for name in mido.get_output_names():
    if "loopMIDI" in name:
        port_name = name
        break

if not port_name:
    print("ERROR: loopMIDI port not found! Make sure loopMIDI is running.")
    exit()

print(f"Connected to: {port_name}")
midi_out = mido.open_output(port_name)

# ── Helper: send MIDI CC message ─────────────────────────────
def send_cc(channel, control, value):
    # value must be 0-127
    value = max(0, min(127, int(value)))
    msg = mido.Message('control_change', channel=0, control=control, value=value)
    midi_out.send(msg)

# ── Main loop ────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
print("\nHand control started!")
print("Move hand UP/DOWN = controls CC1 (e.g. tremolo)")
print("Move hand LEFT/RIGHT = controls CC2 (e.g. reverb)")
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

            # Use wrist position (landmark 0) for control
            wrist = hand[0]
            x = wrist.x  # 0.0 (left) to 1.0 (right)
            y = wrist.y  # 0.0 (top) to 1.0 (bottom)

            # Convert to MIDI 0-127
            cc1_val = int((1 - y) * 127)  # UP = higher value
            cc2_val = int(x * 127)        # RIGHT = higher value

            # Send MIDI
            send_cc(0, 1, cc1_val)   # CC1 = up/down
            send_cc(0, 2, cc2_val)   # CC2 = left/right

            # Draw dots
            for lm in hand:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

            # Show values on screen
            cv2.putText(frame, f"UP/DOWN (CC1): {cc1_val}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"LEFT/RIGHT (CC2): {cc2_val}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No hand detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Hand Control", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
midi_out.close()