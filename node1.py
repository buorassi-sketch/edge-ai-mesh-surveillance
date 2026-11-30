# In MeshNode class, add a method for real detection
def real_detection_loop(self):
    import cv2
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(0)  # or assign different indices per node
    while self.running:
        ret, frame = cap.read()
        if ret:
            results = model(frame)
            # Check if any person detected (you can customize)
            for r in results:
                for box in r.boxes:
                    if int(box.cls) == 0:  # person class
                        self.send_alert('person', TTL)
                        break  # avoid multiple alerts from same frame
            # Optionally show frame
            # cv2.imshow(f"Node {self.node_id}", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    cap.release()
    cv2.destroyAllWindows()