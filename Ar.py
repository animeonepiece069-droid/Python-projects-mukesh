"""
AR Hand Drawing - Polished Tutorial-style Version (Left/Right Fix Applied)
Features:
 - 1280x720 webcam canvas
 - Top color palette; pinch (index + thumb) to select color
 - Pinch distance controls brush thickness
 - Neon/Glow brush + Normal brush (toggle with 'b')
 - Eraser by pinching index+middle together
 - Undo (u), Save image (s), Clear (c), Record (r), Quit (q)
 - Landmark X coordinates mirrored so drawing matches the selfie view
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time
import math
import os

# -------- Parameters --------
WIDTH = 1280
HEIGHT = 720
FPS = 20
PALETTE = [
    ((0, 0, 255), "Red"),
    ((255, 0, 0), "Blue"),
    ((0, 255, 0), "Green"),
    ((0, 255, 255), "Yellow"),
    ((255, 0, 255), "Magenta"),
    ((255, 255, 255), "White"),
    ((0, 0, 0), "Black")
]
PALETTE_Y = 10
PALETTE_H = 60
PALETTE_MARGIN = 10
BRUSH_MIN = 4
BRUSH_MAX = 80
NEON_LAYERS = [12, 6, 0]  # outer to inner (wider first)

# -------- Setup mediapipe & camera --------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.6)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

# Canvas and state
canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
prev_pos = None
color = PALETTE[0][0]
brush_size = 12
is_neon = True
recording = False
video_writer = None
undo_stack = []
strokes_since_undo = 0

# smooth buffer for drawing
pts = deque(maxlen=512)  # store recent points for smoothing

def distance(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def draw_palette(img):
    x = PALETTE_MARGIN
    slot_w = (WIDTH - (len(PALETTE)+1)*PALETTE_MARGIN) // len(PALETTE)
    rects = []
    for i, (col, name) in enumerate(PALETTE):
        rx = x + i*(slot_w + PALETTE_MARGIN)
        ry = PALETTE_Y
        cv2.rectangle(img, (rx, ry), (rx+slot_w, ry+PALETTE_H), (50,50,50), -1)
        # color circle
        cv2.circle(img, (rx + slot_w//2, ry + PALETTE_H//2), 24, col, -1)
        # label (small)
        cv2.putText(img, name, (rx+8, ry+PALETTE_H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        rects.append((rx, ry, rx+slot_w, ry+PALETTE_H, col))
    return rects

def lm_to_point_mirrored(lm, w, h):
    """
    Convert a Mediapipe landmark to (x,y) pixel coords AND mirror x to match the displayed (flipped) frame.
    """
    orig_x = int(lm.x * w)
    orig_y = int(lm.y * h)
    # Mirror horizontally so that landmarks match the flipped (selfie) display
    mirrored_x = w - orig_x
    return (mirrored_x, orig_y)

def save_canvas_image(img, name="drawing.png"):
    cv2.imwrite(name, img)
    print("Saved", name)

def draw_corrected_hand(hud, landmarks_points):
    """
    Draw small circles for landmarks and lines for connections using corrected (mirrored) coords.
    landmarks_points: list of (x,y) tuples for landmarks 0..20
    """
    # draw connections
    for connection in mp_hands.HAND_CONNECTIONS:
        start_idx = connection[0]
        end_idx = connection[1]
        if start_idx < len(landmarks_points) and end_idx < len(landmarks_points):
            p1 = landmarks_points[start_idx]
            p2 = landmarks_points[end_idx]
            cv2.line(hud, p1, p2, (180,180,180), 2)
    # draw landmarks points
    for p in landmarks_points:
        cv2.circle(hud, p, 4, (255,255,255), -1)

# Main loop
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror the camera feed like a selfie so left/right matches user's expectation
        frame = cv2.flip(frame, 1)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape

        res = hands.process(frame_rgb)

        # Draw palette on a HUD copy (so palette doesn't get drawn into the actual canvas)
        hud = frame.copy()
        rects = draw_palette(hud)

        index_tip = None
        thumb_tip = None
        middle_tip = None
        hand_present = False
        if res.multi_hand_landmarks:
            hand_present = True
            handLms = res.multi_hand_landmarks[0]

            # Build list of mirrored landmark points (0..20)
            lm_points = []
            for lm in handLms.landmark:
                lm_points.append(lm_to_point_mirrored(lm, w, h))

            # Draw corrected skeleton & landmarks using mirrored coords
            draw_corrected_hand(hud, lm_points)

            # Use corrected points for index/thumb/middle
            index_tip = lm_points[8]
            thumb_tip = lm_points[4]
            middle_tip = lm_points[12]

            # show cursor
            cv2.circle(hud, index_tip, 8, (255,255,255), -1)

            # Detect pinch (thumb + index)
            pinch_dist = distance(index_tip, thumb_tip)
            # Map pinch distance to brush size (smaller distance => smaller brush)
            # For mapping, choose typical pinch thresholds based on frame size
            pct = np.clip((pinch_dist - 20) / (200 - 20), 0.0, 1.0)
            new_brush = int(BRUSH_MAX - (BRUSH_MAX - BRUSH_MIN) * pct)
            brush_size = int(np.clip(new_brush, BRUSH_MIN, BRUSH_MAX))

            # Selection: if index is inside any color rect and pinch happens (distance < threshold)
            selected_color = None
            for (rx1, ry1, rx2, ry2, col) in rects:
                if rx1 < index_tip[0] < rx2 and ry1 < index_tip[1] < ry2:
                    # highlight
                    cv2.rectangle(hud, (rx1, ry1), (rx2, ry2), (200,200,200), 2)
                    if pinch_dist < 45:  # pinch to pick color
                        selected_color = col
                        # small delay edge: push to undo stack to avoid rapid repeated pushes
                        if len(undo_stack) == 0 or not np.array_equal(undo_stack[-1], canvas):
                            undo_stack.append(canvas.copy())
                        time.sleep(0.12)
            if selected_color is not None:
                color = selected_color

            # Eraser detection: index + middle pinched together (close each other)
            eraser_mode = (distance(index_tip, middle_tip) < 40)

            # Drawing logic:
            # If index finger up and not middle up -> draw
            # We'll detect drawing intent by checking if index is extended and not closed (heuristic)
            # Simpler: If index visible and not pinching AND not selecting palette -> draw
            is_pinch = pinch_dist < 45
            selecting = any(rx1 < index_tip[0] < rx2 and ry1 < index_tip[1] < ry2 for (rx1,ry1,rx2,ry2,col) in rects)

            if not is_pinch and not selecting:
                # record the point into deque for smoothing
                pts.appendleft(index_tip)
                # store current canvas for undo only when starting a new stroke
                if len(pts) == 1:
                    undo_stack.append(canvas.copy())
                # draw smoothed segments from pts
                for i in range(1, min(len(pts), 8)):
                    if pts[i-1] is None or pts[i] is None:
                        continue
                    # interpolate between pts[i-1] and pts[i] with thickness
                    p1 = pts[i-1]
                    p2 = pts[i]
                    if eraser_mode:
                        # large black stroke for eraser
                        cv2.line(canvas, p1, p2, (0,0,0), max(40, brush_size+20))
                    else:
                        if is_neon:
                            # draw multiple layers outward to create glow
                            for extra in NEON_LAYERS:
                                thickness = max(1, brush_size + extra)
                                cv2.line(canvas, p1, p2, color, thickness)
                        else:
                            cv2.line(canvas, p1, p2, color, brush_size)
            else:
                # if not drawing, slowly clear pts to avoid jumps
                if len(pts) > 0:
                    pts.popleft()

        else:
            # no hand detected, clear draw buffer
            pts.clear()

        # Combine hud and canvas for display
        display = cv2.addWeighted(hud, 0.6, canvas, 0.4, 0)

        # HUD / status text
        rec_text = "REC" if recording else "IDLE"
        tool = "Eraser" if (hand_present and (middle_tip is not None and index_tip is not None and distance(index_tip, middle_tip) < 40)) else ("Neon Brush" if is_neon else "Brush")
        cv2.putText(display, f"Tool: {tool}", (10, HEIGHT-60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220,220,220), 2)
        cv2.putText(display, f"Brush: {brush_size}", (10, HEIGHT-30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220,220,220), 2)
        cv2.putText(display, f"Color: {color}", (250, HEIGHT-30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220,220,220), 2)
        cv2.putText(display, f"Record: {rec_text} (r to toggle)", (430, HEIGHT-30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10,240,10) if recording else (200,200,200), 2)
        cv2.putText(display, "s:save u:undo c:clear b:brush toggle q:quit", (10, HEIGHT-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        # Show
        cv2.imshow("AR Hand Drawing - Polished", display)

        # Recording
        if recording:
            if video_writer is None:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter('ar_drawing_record.mp4', fourcc, FPS, (WIDTH, HEIGHT))
            # write the combined frame
            video_writer.write(display)

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # save only the canvas (without hud)
            save_canvas_image(canvas, name=f"drawing_{int(time.time())}.png")
        elif key == ord('c'):
            # clear canvas
            undo_stack.append(canvas.copy())
            canvas[:] = 0
        elif key == ord('u'):
            if undo_stack:
                canvas = undo_stack.pop()
        elif key == ord('b'):
            is_neon = not is_neon
        elif key == ord('r'):
            # toggle recording
            recording = not recording
            if not recording and video_writer is not None:
                video_writer.release()
                video_writer = None
                print("Saved recording ar_drawing_record.mp4")
        # else continue

finally:
    if video_writer is not None:
        video_writer.release()
    cap.release()
    cv2.destroyAllWindows()
