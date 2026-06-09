import cv2
import numpy as np

mean_face = np.load("models/mean_face.npy")
eigenfaces = np.load("models/eigenfaces.npy")
projections = np.load("models/projections.npy")
labels = np.load("models/labels.npy")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(50, 50)
    )

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (100, 100))

        face_vector = face.flatten().astype(np.float32)
        face_centered = face_vector - mean_face
        face_projection = face_centered @ eigenfaces.T

        distances = np.linalg.norm(
            projections - face_projection,
            axis=1
        )

        best_index = np.argmin(distances)

        name = labels[best_index]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 255), 2)
        cv2.putText(
            frame,
            name,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()