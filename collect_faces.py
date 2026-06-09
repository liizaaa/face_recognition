import cv2
import os

#НАСТРОЙКИ
person_name = "natashagoleneva"   #поменяй на нужное имя (латиницей)
save_path = f"dataset/{person_name}"
max_images = 100

#создаём папку если нет
os.makedirs(save_path, exist_ok=True)

#детектор лиц
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

count = 0

print("Жми SPACE чтобы сделать фото, ESC чтобы выйти")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        #рисуем рамку
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 255), 2)

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

    cv2.imshow("Collect Faces", frame)

    key = cv2.waitKey(1)

    if key == 32 and len(faces) > 0:  #SPACE
        count += 1
        file_name = f"{save_path}/{count}.jpg"
        cv2.imwrite(file_name, face)
        print(f"Сохранено: {file_name}")

    elif key == 27:  #ESC
        break

    if count >= max_images:
        break

cap.release()
cv2.destroyAllWindows()

print("Готово, ты красавчик (ну почти)")