import cv2
import mediapipe as mp
from utils import init_camera, draw_face_mesh


# Inicializar los modulos
mp_face_mesh = mp.solutions.face_mesh

#configurar la camara
cap = init_camera()

#Configurar el detector de rostros
with mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
) as face_mesh:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convertir la imagen a RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Procesar la imagen para detectar la malla facial
        results = face_mesh.process(rgb_frame)

        # Dibujar la malla facial en el frame original
        annotated_frame = draw_face_mesh(frame, results)

        # Mostrar el frame anotado
        cv2.imshow('Face Mesh', annotated_frame)

        # Salir con la tecla 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
    #liberar la camara  y cerrar las ventanas
    cap.release()
    cv2.destroyAllWindows()