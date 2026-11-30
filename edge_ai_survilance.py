import cv2
import time
import logging
import shutil
from pathlib import Path
from ultralytics import YOLO

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SurveillanceNode:
    """
    A single edge-AI surveillance node with motion pre-filtering,
    YOLO object detection, snapshot/recording, and storage management.
    Designed to be extended with mesh networking.
    """

    def __init__(self,
                 camera_id=0,
                 width=1280,
                 height=720,
                 frame_skip=3,
                 motion_threshold=5000,
                 conf_threshold=0.6,
                 target_objects=("person", "car"),
                 record_duration=10,
                 snapshot_dir="snapshots",
                 recording_dir="recordings",
                 max_storage_percent=80,
                 trigger_cooldown=5):
        """
        Parameters:
            camera_id: int or video path
            width, height: camera resolution
            frame_skip: run YOLO every N frames
            motion_threshold: min contour area to trigger motion
            conf_threshold: YOLO confidence threshold
            target_objects: list of class names to detect
            record_duration: seconds to record after trigger
            snapshot_dir, recording_dir: folders for output
            max_storage_percent: max disk usage before cleanup
            trigger_cooldown: seconds to wait before allowing another trigger
        """
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.frame_skip = frame_skip
        self.motion_threshold = motion_threshold
        self.conf_threshold = conf_threshold
        self.target_objects = target_objects
        self.record_duration = record_duration
        self.snapshot_dir = Path(snapshot_dir)
        self.recording_dir = Path(recording_dir)
        self.max_storage_percent = max_storage_percent
        self.trigger_cooldown = trigger_cooldown

        # Create directories if they don't exist
        self.snapshot_dir.mkdir(exist_ok=True)
        self.recording_dir.mkdir(exist_ok=True)

        # Load YOLO model (use "yolo11n.pt" for YOLO11n)
        logger.info("Loading YOLO model...")
        self.model = YOLO("yolo11n.pt")  # change to "yolo11n.pt" if available
        self.class_names = self.model.names

        # Initialize camera
        logger.info(f"Opening camera {camera_id}...")
        self.cap = cv2.VideoCapture(camera_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise IOError("Cannot open camera")

        # Background subtractor for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)

        # State variables
        self.frame_count = 0
        self.last_detection_results = None  # store last YOLO output for drawing
        self.recording = False
        self.video_writer = None
        self.record_start_time = 0
        self.last_trigger_time = 0
        self.running = True

        # For FPS calculation
        self.prev_time = time.time()
        self.fps = 0

    def check_storage(self):
        """Ensure disk usage is below max_storage_percent; delete oldest recordings if needed."""
        total, used, free = shutil.disk_usage("/")
        used_percent = used / total * 100
        if used_percent > self.max_storage_percent:
            logger.warning(f"Disk usage {used_percent:.1f}% > {self.max_storage_percent}%. Cleaning old recordings...")
            # Delete oldest files until under threshold
            files = sorted(self.recording_dir.glob("*"), key=lambda p: p.stat().st_ctime)
            for f in files:
                if used_percent <= self.max_storage_percent:
                    break
                try:
                    f.unlink()
                    logger.info(f"Deleted {f}")
                    used, total, _ = shutil.disk_usage("/")
                    used_percent = used / total * 100
                except Exception as e:
                    logger.error(f"Failed to delete {f}: {e}")

    def save_snapshot(self, frame):
        """Save a snapshot with timestamp."""
        timestamp = int(time.time())
        filename = self.snapshot_dir / f"event_{timestamp}.jpg"
        cv2.imwrite(str(filename), frame)
        logger.info(f"Snapshot saved: {filename}")

    def start_recording(self, frame):
        """Start a new recording."""
        timestamp = int(time.time())
        filename = self.recording_dir / f"event_{timestamp}.avi"
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        height, width, _ = frame.shape
        self.video_writer = cv2.VideoWriter(str(filename), fourcc, 20.0, (width, height))
        self.recording = True
        self.record_start_time = time.time()
        logger.info(f"Recording started: {filename}")

    def stop_recording(self):
        """Stop the current recording."""
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None
        self.recording = False
        logger.info("Recording stopped")

    def send_alert(self, label, confidence):
        """
        Placeholder for mesh network integration.
        Override this method or extend the class to send alerts over the mesh.
        """
        # For now, just log
        logger.info(f"MESH ALERT: {label} detected with confidence {confidence:.2f}")
        # Example: self.mesh_node.send_alert({'node_id': self.node_id, 'label': label, ...})

    def process_frame(self, frame):
        # Motion detection
        fg_mask = self.bg_subtractor.apply(frame)
        thresh = cv2.threshold(fg_mask, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        motion_detected = any(cv2.contourArea(c) > self.motion_threshold for c in contours)

        # Fresh detections (for triggering)
        fresh_detections = []

        # Run YOLO only on motion frames and at the specified interval
        if motion_detected and (self.frame_count % self.frame_skip == 0):
            results = self.model(frame, verbose=False)
            self.last_detection_results = results  # store for drawing on skipped frames

            # Parse fresh detections (for triggering)
            if results is not None:
                for result in results:
                    boxes = result.boxes
                    if boxes is None:
                        continue
                    for box in boxes:
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        label = self.class_names[cls]
                        if label in self.target_objects and conf > self.conf_threshold:
                            fresh_detections.append((label, conf))
        else:
            # Use last detection results for drawing (may be None initially)
            results = self.last_detection_results

        # Draw bounding boxes (using either fresh or stored results)
        if results is not None:
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    label = self.class_names[cls]
                    if label in self.target_objects and conf > self.conf_threshold:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        text = f"{label} {conf:.2f}"
                        cv2.putText(frame, text, (x1, y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # Trigger events based ONLY on fresh detections
        current_time = time.time()
        if fresh_detections and (current_time - self.last_trigger_time) > self.trigger_cooldown:
            label, conf = fresh_detections[0]  # take the first detected object
            logger.info(f"TRIGGER: {label} detected")
            self.save_snapshot(frame)
            self.check_storage()
            if not self.recording:
                self.start_recording(frame)
            self.send_alert(label, conf)
            self.last_trigger_time = current_time

        # Continue recording if active
        if self.recording and self.video_writer:
            self.video_writer.write(frame)
            if time.time() - self.record_start_time > self.record_duration:
                self.stop_recording()

        # FPS calculation and display
        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 * (1.0 / (now - self.prev_time))
        self.prev_time = now
        cv2.putText(frame, f"FPS: {int(self.fps)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        return frame

    def run(self):
        """Main loop – captures frames and processes them."""
        logger.info("Surveillance node started. Press ESC to exit.")
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    logger.error("Failed to grab frame")
                    break

                self.frame_count += 1
                frame = self.process_frame(frame)

                cv2.imshow("Edge AI Surveillance", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
        finally:
            self.cleanup()

    def cleanup(self):
        """Release resources."""
        logger.info("Cleaning up...")
        self.running = False
        if self.recording:
            self.stop_recording()
        self.cap.release()
        cv2.destroyAllWindows()
        logger.info("Shutdown complete.")

# ---------------------------------------------------------------------
if __name__ == "__main__":
    # You can easily change parameters here
    node = SurveillanceNode(
        camera_id=0,
        width=1280,
        height=720,
        frame_skip=3,
        motion_threshold=5000,
        conf_threshold=0.6,
        target_objects=("person", "car"),
        record_duration=10,
        snapshot_dir="snapshots",
        recording_dir="recordings",
        max_storage_percent=80,
        trigger_cooldown=5
    )
    node.run()