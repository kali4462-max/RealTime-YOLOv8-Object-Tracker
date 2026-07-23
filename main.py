import cv2
import time
from ultralytics import YOLO

def main():
    # Load YOLOv8 model
    model = YOLO("yolov8n.pt")

    # Open camera
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    # Set frame dimensions for smooth performance
    cap.set(3, 640)
    cap.set(4, 480)

    p_time = 0

    print("Running YOLOv8 Tracker. Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run tracking (verbose=False keeps terminal clean)
        results = model.track(frame, persist=True, verbose=False)

        # Plot bounding boxes
        annotated_frame = results[0].plot()

        # Calculate FPS
        c_time = time.time()
        fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
        p_time = c_time

        # Count detected objects
        object_count = len(results[0].boxes) if results[0].boxes is not None else 0

        # Display FPS and Object Count on screen
        cv2.putText(annotated_frame, f"FPS: {int(fps)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Objects Detected: {object_count}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Show result window
        cv2.imshow("YOLOv8 Real-Time Detection & Tracking", annotated_frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()