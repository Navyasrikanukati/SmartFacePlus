import cv2
import os

# Step 1: Create dataset folder and subfolders
emotions = ["happy", "sad", "angry", "surprise", "neutral"]
for emotion in emotions:
    os.makedirs(os.path.join("dataset", emotion), exist_ok=True)

print("✅ All emotion folders created successfully:")
for emotion in emotions:
    print(f"- dataset/{emotion}")

# Step 2: Choose emotion to capture
print("\nSelect the emotion you want to capture:")
for idx, emotion in enumerate(emotions, start=1):
    print(f"{idx}. {emotion}")

choice = int(input("Enter the number of the emotion: "))
if choice < 1 or choice > len(emotions):
    print("❌ Invalid choice. Exiting...")
    exit()

emotion_label = emotions[choice - 1]
save_path = os.path.join("dataset", emotion_label)

# Step 3: Capture images from webcam
cap = cv2.VideoCapture(0)
count = 0

print(f"\n📷 Capturing images for '{emotion_label}'. Press 'q' to stop.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Show live feed
    cv2.imshow("Capture Dataset", frame)

    # Preprocess: resize to 48x48 grayscale
    resized_img = cv2.resize(frame, (48, 48))
    gray_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)

    # Save image
    img_name = os.path.join(save_path, f"{emotion_label}_{count}.jpg")
    cv2.imwrite(img_name, gray_img)
    count += 1

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print(f"✅ Saved {count} images for '{emotion_label}' in {save_path}")
