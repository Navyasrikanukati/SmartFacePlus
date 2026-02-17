import os

train_path = "dataset/train"

for emotion in os.listdir(train_path):
    count = len(os.listdir(os.path.join(train_path, emotion)))
    print(emotion, ":", count)
