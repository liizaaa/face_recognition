import os
import cv2
import numpy as np

DATASET_PATH = "dataset"

faces = []
labels = []

for person in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person)

    if not os.path.isdir(person_path):
        continue

    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        # Все изображения приводим к одному размеру
        image = cv2.resize(image, (100, 100))

        print(image.shape)

        faces.append(image.flatten())
        labels.append(person)

faces = np.array(faces, dtype=np.float32)

# Среднее лицо
mean_face = np.mean(faces, axis=0)

# Центрирование
faces_centered = faces - mean_face

# PCA через SVD
U, S, Vt = np.linalg.svd(faces_centered, full_matrices=False)

# Берём первые 30 главных компонент
k = 30
eigenfaces = Vt[:k]

# Проекция обучающих изображений
projections = faces_centered @ eigenfaces.T

np.save("models/mean_face.npy", mean_face)
np.save("models/eigenfaces.npy", eigenfaces)
np.save("models/projections.npy", projections)
np.save("models/labels.npy", labels)

print("Модель обучена")