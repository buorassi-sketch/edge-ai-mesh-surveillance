import cv2
import time
from ultralytics import YOLO

# Load YOLO model (nano version - lightweight)
model = YOLO("yolov8n.pt")

# Open camera (0 = default webcam)
cap = cv2.VideoCapture(0)

# Set camera resolution for Raspberry Pi performance
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

prev_time = 0

while True:

    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame, stream=True)

    for r in results:
        boxes = r.boxes

        for box in boxes:

            # Bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Confidence score
            conf = float(box.conf[0])

            # Class ID
            cls = int(box.cls[0])

            label = model.names[cls]

            # Only show high confidence detections
            if conf > 0.5:

                # Draw rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

                # Label text
                text = f"{label} {conf:.2f}"

                cv2.putText(frame,
                            text,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0,255,0),
                            2)

    # Calculate FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    cv2.putText(frame,
                f"FPS: {int(fps)}",
                (10,30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255,0,0),
                2)

    cv2.imshow("Edge AI Surveillance", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()