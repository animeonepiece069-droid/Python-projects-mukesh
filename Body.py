"""
Full-Body Green Hologram AR Duplicate
- Uses MediaPipe Holistic (Pose + Hands)
- Draws dots at all landmarks (full body)
- Connects skeleton joints
- Mirrored horizontally
"""

import cv2
import mediapipe as mp
import numpy as np

# Setup
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

# Drawing utils
pose_connections = mp_holistic.POSE_CONNECTIONS
hand_connections = mp_holistic.HAND_CONNECTIONS

def mirror(x, width):
    return int(width - x)

def draw_landmarks(img, landmarks, width, height, connections=None, color=(0,255,0)):
    points = []
    for lm in landmarks:
        x, y = int(lm.x * width), int(lm.y * height)
        points.append((x, y))
        cv2.circle(img, (x, y), 5, color, -1)
    if connections:
        for start_idx, end_idx in connections:
            if start_idx < len(points) and end_idx < len(points):
                cv2.line(img, points[start_idx], points[end_idx], color, 2)
    return points

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = holistic.process(rgb)

    hologram = np.zeros_like(frame)

    # Pose landmarks
    if results.pose_landmarks:
        draw_landmarks(hologram, results.pose_landmarks.landmark, w, h, pose_connections, (0,255,0))

    # Left hand
    if results.left_hand_landmarks:
        draw_landmarks(hologram, results.left_hand_landmarks.landmark, w, h, hand_connections, (0,255,0))

    # Right hand
    if results.right_hand_landmarks:
        draw_landmarks(hologram, results.right_hand_landmarks.landmark, w, h, hand_connections, (0,255,0))

    # Face (optional, can comment if not needed)
    if results.face_landmarks:
        draw_landmarks(hologram, results.face_landmarks.landmark, w, h, None, (0,255,0))

    # Combine hologram with camera
    output = cv2.addWeighted(frame, 0.2, hologram, 0.8, 0)
    cv2.putText(output, "Full Body Green Hologram Duplicate (Q to Quit)", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Full Body Hologram", output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
