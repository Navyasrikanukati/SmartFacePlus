import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# Load emotion model
model = load_model("emotion_model.h5")
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Color map for emotions (BGR format)
emotion_colors = {
    'angry': (0, 0, 255),      # Red
    'disgust': (0, 128, 0),    # Dark Green
    'fear': (128, 0, 128),     # Purple
    'happy': (0, 255, 255),    # Yellow
    'neutral': (200, 200, 200),# Gray
    'sad': (255, 0, 0),        # Blue
    'surprise': (0, 165, 255)  # Orange
}

# Mediapipe setup
mp_face_mesh = mp.solutions.face_mesh
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.5)

# Webcam
cap = cv2.VideoCapture(0)
current_emotion = 'neutral'  # Default

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Face mesh detection
    mesh_results = face_mesh.process(rgb_frame)

    # Face detection for emotion prediction
    detection_results = face_detection.process(rgb_frame)
    if detection_results.detections:
        for detection in detection_results.detections:
            bboxC = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x, y = int(bboxC.xmin * w), int(bboxC.ymin * h)
            bw, bh = int(bboxC.width * w), int(bboxC.height * h)

            # Crop face for emotion prediction
            face_roi = frame[y:y+bh, x:x+bw]
            if face_roi.size > 0:
                gray_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                gray_roi = cv2.resize(gray_roi, (48, 48))
                gray_roi = gray_roi.astype('float32') / 255.0
                gray_roi = np.expand_dims(gray_roi, axis=-1)
                gray_roi = np.expand_dims(gray_roi, axis=0)

                # Predict
                predictions = model.predict(gray_roi, verbose=0)
                current_emotion = emotion_labels[np.argmax(predictions)]
                confidence = np.max(predictions)

                # Draw face box & label
                cv2.rectangle(frame, (x, y), (x+bw, y+bh), emotion_colors[current_emotion], 2)
                cv2.putText(frame, f"{current_emotion} ({confidence:.2f})", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, emotion_colors[current_emotion], 2)

    # Draw face mesh with emotion color
    if mesh_results.multi_face_landmarks:
        for face_landmarks in mesh_results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=emotion_colors.get(current_emotion, (255, 255, 255)),
                    thickness=1,
                    circle_radius=1
                )
            )

    cv2.imshow("SmartFace+ Real-Time Emotion & Color Mesh", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
