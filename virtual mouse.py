import cv2
import mediapipe as mp
import pyautogui

# Initialize mediapipe hand detector
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Get screen size
screen_w, screen_h = pyautogui.size()

# Open webcam
cap = cv2.VideoCapture(0)

# Smoothing factor
smoothening = 5
plocX, plocY = 0, 0
clocX, clocY = 0, 0

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            # Index finger tip (id=8) and middle finger tip (id=12)
            x1, y1 = lm_list[8]
            x2, y2 = lm_list[12]
            x_thumb, y_thumb = lm_list[4]

            # Draw hand landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Check which fingers are up
            fingers_up = []
            if lm_list[8][1] < lm_list[6][1]:
                fingers_up.append(1)
            else:
                fingers_up.append(0)

            if lm_list[12][1] < lm_list[10][1]:
                fingers_up.append(1)
            else:
                fingers_up.append(0)

            # Move Mode (Only Index Finger Up)
            if fingers_up == [1, 0]:
                x3 = np.interp(x1, (100, w - 100), (0, screen_w))
                y3 = np.interp(y1, (100, h - 100), (0, screen_h))

                # Smooth the movement
                clocX = plocX + (x3 - plocX) / smoothening
                clocY = plocY + (y3 - plocY) / smoothening

                pyautogui.moveTo(screen_w - clocX, clocY)
                plocX, plocY = clocX, clocY

                cv2.circle(frame, (x1, y1), 10, (0, 255, 0), cv2.FILLED)

            # Left Click (Index and Middle Fingers Close)
            if fingers_up == [1, 1]:
                distance = ((x2 - x1)**2 + (y2 - y1)**2) ** 0.5
                if distance < 40:
                    cv2.circle(frame, (x1, y1), 15, (0, 0, 255), cv2.FILLED)
                    pyautogui.click()
                    cv2.putText(frame, "Left Click", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Right Click (Thumb and Index Finger Close)
            distance_thumb = ((x_thumb - x1)**2 + (y_thumb - y1)**2) ** 0.5
            if distance_thumb < 40:
                pyautogui.rightClick()
                cv2.putText(frame, "Right Click", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Virtual Hand Mouse", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break  # ESC to exit

cap.release()
cv2.destroyAllWindows()
