import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import os

# Load trained emotion model
model = load_model("emotion_model.h5")
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Feedback messages
feedback_dict = {
    "angry": "Take a deep breath, it will be okay.",
    "disgust": "Let's find something pleasant to focus on.",
    "fear": "You’re safe now, everything is fine.",
    "happy": "Keep smiling, it’s contagious!",
    "neutral": "Nice and calm, steady as you go.",
    "sad": "I’m here for you, brighter days ahead.",
    "surprise": "Wow! That’s unexpected!"
}

# Load emoji images
emoji_folder = "emojis"
emoji_images = {}
for label in emotion_labels:
    path = os.path.join(emoji_folder, f"{label}.png")
    if os.path.exists(path):
        emoji_images[label] = cv2.imread(path, cv2.IMREAD_UNCHANGED)  # Load with alpha

# Mediapipe setup
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.5)

def overlay_emoji(frame, emoji, x, y, width=70, height=70):
    """Overlay PNG emoji above face (supports transparency)."""
    if emoji is None:
        return frame
    emoji = cv2.resize(emoji, (width, height))
    y1, y2 = max(0, y-height-10), y-10
    x1, x2 = x, x+width

    if y1 < 0 or x1 < 0 or y2 > frame.shape[0] or x2 > frame.shape[1]:
        return frame  # Skip if out of bounds

    alpha_s = emoji[:, :, 3] / 255.0
    alpha_l = 1.0 - alpha_s

    for c in range(0, 3):
        frame[y1:y2, x1:x2, c] = (alpha_s * emoji[:, :, c] +
                                  alpha_l * frame[y1:y2, x1:x2, c])
    return frame

# Start webcam
cap = cv2.VideoCapture(0)
current_emotion = ""
feedback_message = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    detection_results = face_detection.process(rgb_frame)
    if detection_results.detections:
        for detection in detection_results.detections:
            bboxC = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x, y = int(bboxC.xmin * w), int(bboxC.ymin * h)
            bw, bh = int(bboxC.width * w), int(bboxC.height * h)

            face_roi = frame[y:y+bh, x:x+bw]
            if face_roi.size > 0:
                gray_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                gray_roi = cv2.resize(gray_roi, (48, 48))
                gray_roi = gray_roi.astype('float32') / 255.0
                gray_roi = np.expand_dims(gray_roi, axis=-1)
                gray_roi = np.expand_dims(gray_roi, axis=0)

                predictions = model.predict(gray_roi, verbose=0)
                label = emotion_labels[np.argmax(predictions)]

                if label != current_emotion:
                    current_emotion = label
                    feedback_message = feedback_dict.get(label, "You're doing great!")

                # Draw face box + label
                cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
                cv2.putText(frame, f"{label}", (x, y - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

                # Overlay emoji above head
                if label in emoji_images:
                    frame = overlay_emoji(frame, emoji_images[label], x, y - 10)

                # Show feedback text below face
                cv2.putText(frame, feedback_message, (x, y + bh + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("SmartFace+ Day 6 - Emoji + Feedback", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
