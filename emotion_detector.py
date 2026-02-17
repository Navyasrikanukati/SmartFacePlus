import cv2
from deepface import DeepFace

# Emotion colors
emotion_colors = {
    'happy': (0, 255, 0),      # Green
    'sad': (255, 0, 0),        # Blue
    'angry': (0, 0, 255),      # Red
    'surprise': (255, 255, 0), # Cyan
    'neutral': (200, 200, 200),# Gray
    'fear': (128, 0, 128),     # Purple
    'disgust': (0, 128, 0)     # Dark green
}

cap = cv2.VideoCapture(0)
print("Press 'q' to quit...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        results = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

        # Ensure results is a list
        if not isinstance(results, list):
            results = [results]

        for result in results:
            emotion = result['dominant_emotion']
            color = emotion_colors.get(emotion.lower(), (255, 255, 255))

            # If face region exists, draw a box
            if 'region' in result and all(k in result['region'] for k in ['x', 'y', 'w', 'h']):
                x, y, w, h = result['region']['x'], result['region']['y'], result['region']['w'], result['region']['h']
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, emotion, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            else:
                # No region, just put text at top-left
                cv2.putText(frame, emotion, (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    except Exception as e:
        print("Error:", e)

    cv2.imshow("SmartFace+ Emotion Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
