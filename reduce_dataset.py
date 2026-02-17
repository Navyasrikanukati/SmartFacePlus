import os
import random

# Path to your train dataset folder
dataset_path = "dataset/train"

# Maximum images per class
MAX_IMAGES = 300

for emotion in os.listdir(dataset_path):
    emotion_folder = os.path.join(dataset_path, emotion)

    if os.path.isdir(emotion_folder):
        images = os.listdir(emotion_folder)

        print(f"\nProcessing {emotion}...")
        print(f"Total images before: {len(images)}")

        # Shuffle images randomly
        random.shuffle(images)

        # Keep only first 300
        images_to_delete = images[MAX_IMAGES:]

        for img in images_to_delete:
            img_path = os.path.join(emotion_folder, img)
            os.remove(img_path)

        print(f"Remaining images: {len(os.listdir(emotion_folder))}")

print("\n✅ Dataset reduced successfully!")
