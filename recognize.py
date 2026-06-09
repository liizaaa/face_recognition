import cv2
import numpy as np


mean_face = np.load("models/mean_face.npy")
eigenfaces = np.load("models/eigenfaces.npy")
projections = np.load("models/projections.npy")
labels = np.load("models/labels.npy")


image = cv2.imread(
    "/Users/elizaveta/PyCharmMiscProject/test5.jpg"
)

if image is None:
    raise FileNotFoundError("Файл test2.jpg не найден")


gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(50, 50)
)

if len(faces) == 0:
    raise Exception("Лицо на фотографии не найдено")

x, y, w, h = faces[0]

face = gray[y:y+h, x:x+w]

#Подготовка изображения

face = cv2.resize(face, (100, 100))

#Для отладки показываем лицо
cv2.imshow("Detected Face", face)
cv2.waitKey(1000)
cv2.destroyAllWindows()

#PCA-преобразование

face_vector = face.flatten().astype(np.float32)

face_centered = face_vector - mean_face

face_projection = face_centered @ eigenfaces.T

#Поиск ближайшего лица

distances = np.linalg.norm(
    projections - face_projection,
    axis=1
)

best_index = np.argmin(distances)

best_distance = distances[best_index]

#Порог подбирается экспериментально, но пока что без него
#THRESHOLD = 2500

print("\nРезультат распознавания:")
print("Минимальное расстояние:", best_distance)
print("Распознан:", labels[best_index])
