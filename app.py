import cv2
import mediapipe as mp
import pygame
import numpy as np
import sys
import os

# Configura aquí el nombre de la carpeta con tus imágenes
image_folder = "image"

# Diccionario de correspondencia movimiento-archivo imagen
robot_imgs = {
    "ambos_abajo": "ambos_abajo.png",
    "ambos_arriba": "ambos_arriba.png",
    "ambos_extendida": "ambos_extendida.png",
    "derecha_arriba_izq_abajo": "derecha_arriba_izq_abajo.png",
    "derecha_arriba_izq_extendida": "derecha_arriba_izq_extendida.png",
    "derecha_extendida_izq_abajo": "derecha_extendida_izq_abajo.png",
    "izquierda_arriba_der_abajo": "izquierda_arriba_der_abajo.png",
    "izquierda_arriba_der_extendida": "izquierda_arriba_der_extendida.png",
    "izquierda_extendida_der_abajo": "izquierda_extendida_der_abajo.png"
}

# Función para detectar el movimiento según los landmarks
def detect_state(landmarks):
    if landmarks is None:
        return "ambos_abajo"
    lm = landmarks.landmark
    
    # Coordenadas normalizadas
    l_wrist = lm[mp.solutions.pose.PoseLandmark.LEFT_WRIST.value]
    r_wrist = lm[mp.solutions.pose.PoseLandmark.RIGHT_WRIST.value]
    l_shoulder = lm[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value]
    r_shoulder = lm[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value]

    # Ancho hombros
    shoulder_width = abs(r_shoulder.x - l_shoulder.x)
    # Distancia horizontal muñeca-hombro
    ratio_l = abs(l_wrist.x - l_shoulder.x) / shoulder_width
    ratio_r = abs(r_wrist.x - r_shoulder.x) / shoulder_width

    # Muñeca arriba del hombro (y menor es arriba en MediaPipe)
    left_up = l_wrist.y < l_shoulder.y - 0.07
    right_up = r_wrist.y < r_shoulder.y - 0.07

    # Brazo extendido (ratio horizontal)
    left_ext = ratio_l > 0.6
    right_ext = ratio_r > 0.6

    # Casos combinados
    if left_up and right_up:
        return "ambos_arriba"
    elif left_ext and right_ext:
        return "ambos_extendida"
    elif right_up and not left_up:
        if left_ext:
            return "derecha_arriba_izq_extendida"
        else:
            return "derecha_arriba_izq_abajo"
    elif left_up and not right_up:
        if right_ext:
            return "izquierda_arriba_der_extendida"
        else:
            return "izquierda_arriba_der_abajo"
    elif left_ext and not right_ext:
        return "izquierda_extendida_der_abajo"
    elif right_ext and not left_ext:
        return "derecha_extendida_izq_abajo"
    else:
        return "ambos_abajo"

# Inicializa Pygame
pygame.init()
screen_width, screen_height = 480, 640
robot_screen = pygame.display.set_mode((screen_width, screen_height))
pygame.display.set_caption("Robot")

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5)

# Archivo de video por parámetro
if len(sys.argv) < 2:
    print("Uso: python app.py video.mp4")
    sys.exit(1)
video_path = sys.argv[1]
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("No se pudo abrir el video")
    sys.exit(1)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(frame_rgb)

    # Detecta el estado/movimiento
    state_detected = detect_state(result.pose_landmarks)

    # Overlay de landmarks en OpenCV
    if result.pose_landmarks:
        mp.solutions.drawing_utils.draw_landmarks(
            frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.imshow('Video/Landmarks', frame)

    # Muestra imagen del robot correspondiente en Pygame
    img_path = os.path.join(image_folder, robot_imgs[state_detected])
    robot_img = pygame.image.load(img_path)
    robot_img = pygame.transform.scale(robot_img, (screen_width, screen_height))
    robot_screen.blit(robot_img, (0, 0))
    pygame.display.flip()

    # Eventos para cerrar
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            cap.release()
            pygame.quit()
            cv2.destroyAllWindows()
            sys.exit()
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.quit()
