from ultralytics import YOLO
import cv2
import numpy as np
from pose_utils import calculate_angle
from collections import deque

# -------------------------------
# CONFIGURACIÓN
# -------------------------------
MODEL_PATH = "yolov8n-pose.pt"
CAMERA_INDEX = 0

ANGLE_DOWN = 80     # codo flexionado
ANGLE_UP = 160      # codo extendido
CONF_THRESHOLD = 0.6
SMOOTHING_WINDOW = 5

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(CAMERA_INDEX)

counter = 0
state = "up"
angle_buffer = deque(maxlen=SMOOTHING_WINDOW)


LEFT_SHOULDER = 5
LEFT_ELBOW = 7
LEFT_WRIST = 9

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Inferencia de pose
    results = model(frame)
    annotated = results[0].plot()

    # Validar detección
    if results[0].keypoints is None:
        cv2.imshow("Contador de Flexiones", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    keypoints = results[0].keypoints.xy[0].cpu().numpy()
    confidences = results[0].keypoints.conf[0].cpu().numpy()

    # Validar confianza del codo
    if confidences[LEFT_ELBOW] < CONF_THRESHOLD:
        cv2.imshow("Contador de Flexiones", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    shoulder = keypoints[LEFT_SHOULDER]
    elbow = keypoints[LEFT_ELBOW]
    wrist = keypoints[LEFT_WRIST]

    # Calcular ángulo del codo
    angle = calculate_angle(shoulder, elbow, wrist)

    # Suavizar ángulo
    angle_buffer.append(angle)
    smooth_angle = sum(angle_buffer) / len(angle_buffer)

    # Máquina de estados para conteo
    if smooth_angle < ANGLE_DOWN and state == "up":
        state = "down"

    if smooth_angle > ANGLE_UP and state == "down":
        counter += 1
        state = "up"

    # Mostrar ángulo
    cv2.putText(
        annotated,
        f"Angulo codo: {int(smooth_angle)}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Mostrar contador
    cv2.putText(
        annotated,
        f"Flexiones: {counter}",
        (30, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3,
        (0, 0, 255),
        3
    )

    cv2.imshow("Contador de Flexiones", annotated)

    # Salir con 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()
