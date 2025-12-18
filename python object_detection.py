# object_detection.py
# Real-time Object Detection using YOLOv8 + OpenCV + cvzone

import cv2
from ultralytics import YOLO
import cvzone
import math

# Load YOLOv8 model (automatically downloads pretrained weights the first time)
model = YOLO("yolov8n.pt")  # small model, fast & accurate

# Open webcam (0 = default camera)
cap = cv2.VideoCapture(0)
cap.set(3, 1280)  # width
cap.set(4, 720)   # height

while True:
    success, img = cap.read()
    if not success:
        print("Camera not found!")
        break

    # Run YOLO inference
    results = model(img, stream=True)

    # Process results
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1

            # Draw rectangle & confidence
            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])

            # Class names from COCO dataset
            class_name = model.names[cls]

            # Draw box and label
            cvzone.cornerRect(img, (x1, y1, w, h))
            cvzone.putTextRect(img, f'{class_name} {conf}', (x1, max(35, y1 - 10)), scale=1, thickness=1)

    cv2.imshow("Spidy Object Detection", img)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
