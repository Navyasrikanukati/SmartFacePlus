import os

# Path to your dataset's 'train' folder
dataset_path = "dataset/train"

# Loop through each emotion folder and count images
for emotion in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, emotion)
    if os.path.isdir(folder_path):
        count = len(os.listdir(folder_path))
        print(f"{emotion}: {count} images")
