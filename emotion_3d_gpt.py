import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import textwrap
import os

print("🚀 SmartFace+ Program Started")

# ----------------- Load Emotion Model -----------------
try:
    model = load_model("emotion_model.h5")
    print("✅ Emotion model loaded")
except:
    print("❌ emotion_model.h5 not found")
    exit()

emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# ----------------- Feedback Messages -----------------
feedback_messages = {
    "angry": "Take a deep breath, you got this",
    "disgust": "Stay calm, things will get better",
    "fear": "You are safe, don’t worry",
    "happy": "You look so cheerful today",
    "neutral": "Nice and calm, keep it balanced",
    "sad": "It’s okay to feel sad, take care",
    "surprise": "Wow, that’s surprising!"
}

# ----------------- Load Emojis -----------------
emoji_folder = "emojis"
emojis = {}

for label in emotion_labels:
    path = os.path.join(emoji_folder, f"{label}.png")
    if os.path.exists(path):
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is not None:
            emojis[label] = cv2.resize(img, (80, 80))

print("✅ Emojis loaded")

# ----------------- Mediapipe Setup -----------------
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.6)

# ----------------- Overlay Emoji Function -----------------
def overlay_emoji(frame, emoji_rgba, top, left):
    eh, ew, _ = emoji_rgba.shape

    if top + eh > frame.shape[0] or left + ew > frame.shape[1]:
        return frame

    bgr = emoji_rgba[:, :, :3]
    alpha = emoji_rgba[:, :, 3] / 255.0

    for c in range(3):
        frame[top:top+eh, left:left+ew, c] = (
            alpha * bgr[:, :, c] +
            (1 - alpha) * frame[top:top+eh, left:left+ew, c]
        )

    return frame

# ----------------- Text Wrap Function -----------------
def draw_wrapped_text(frame, text, pos):
    lines = textwrap.wrap(text, width=40)
    x, y = pos
    for line in lines:
        cv2.putText(frame, line, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)
        y += 25
    return frame

# ----------------- Open Webcam -----------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not opening")
    exit()

print("✅ Camera started")

current_emotion = ""
feedback_text = "Hi! I'm SmartFace+"
stable_count = 0
last_label = ""
last_box = None

# ----------------- Main Loop -----------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Frame not received")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_detection.process(rgb_frame)

    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape

            x = int(bboxC.xmin * w)
            y = int(bboxC.ymin * h)
            bw = int(bboxC.width * w)
            bh = int(bboxC.height * h)

            x = max(0, x)
            y = max(0, y)

            last_box = (x, y, bw, bh)

            face_roi = frame[y:y+bh, x:x+bw]

            if face_roi.size > 0:
                gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (48, 48))
                gray = gray / 255.0
                gray = np.reshape(gray, (1, 48, 48, 1))

                prediction = model.predict(gray, verbose=0)
                label = emotion_labels[np.argmax(prediction)]

                if label == last_label:
                    stable_count += 1
                else:
                    stable_count = 0
                    last_label = label

                if stable_count >= 3:
                    current_emotion = label
                    feedback_text = feedback_messages.get(label, "")

    # Draw Face Box
    if last_box:
        x, y, bw, bh = last_box
        cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
        cv2.putText(frame, current_emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)

    # Draw Emoji
    if current_emotion in emojis:
        h, w, _ = frame.shape
        frame = overlay_emoji(frame, emojis[current_emotion], 20, w-100)

    # Draw Feedback
    h, w, _ = frame.shape
    frame = draw_wrapped_text(frame, feedback_text, (10, h-40))

    cv2.imshow("SmartFace+ Day 7", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ----------------- Release -----------------
cap.release()
cv2.destroyAllWindows()
print("👋 Program Closed")
