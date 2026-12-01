import cv2
import mediapipe as mp
import csv
import os
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from features import extract_features

MODEL_PATH = "models/hand_landmarker.task"
DATA_FILE = "data/gestures_test.csv"

GESTURES = [
    "open_palm",
    "fist",
    "peace",
    "pinch",
    "ok_peacock"
]

SAMPLES_PER_GESTURE = 100
SAMPLE_INTERVAL = 0.12

FEATURE_COLUMNS = [
    "thumb_angle",
    "index_angle",
    "middle_angle",
    "ring_angle",
    "little_angle",
    "thumb_index",
    "index_middle",
    "middle_ring",
    "ring_little",
    "index_reach",
    "middle_reach",
    "ring_reach",
    "little_reach"
]

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam.")
    detector.close()
    raise SystemExit

os.makedirs("data", exist_ok=True)

frame_timestamp = 0

try:
    with open(DATA_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FEATURE_COLUMNS + ["label"])

        for gesture in GESTURES:
            collected = 0
            last_sample_time = 0

            print(f"\nPrepare gesture: {gesture}")
            print("Press SPACE in webcam window to start.")

            while True:
                success, frame = cap.read()

                if not success:
                    raise RuntimeError("Could not read webcam frame.")

                frame = cv2.flip(frame, 1)

                cv2.putText(
                    frame,
                    f"Prepare: {gesture} | SPACE to start | Q to quit",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

                cv2.imshow("VisionHand Data Collection", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord(" "):
                    break

                if key == ord("q"):
                    raise KeyboardInterrupt

            while collected < SAMPLES_PER_GESTURE:
                success, frame = cap.read()

                if not success:
                    raise RuntimeError("Could not read webcam frame.")

                frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                frame_timestamp += 33

                results = detector.detect_for_video(
                    mp_image,
                    frame_timestamp
                )

                if results.hand_landmarks:
                    landmarks = results.hand_landmarks[0]
                    features = extract_features(landmarks)

                    for point in landmarks:
                        x = int(point.x * frame.shape[1])
                        y = int(point.y * frame.shape[0])

                        cv2.circle(
                            frame,
                            (x, y),
                            4,
                            (0, 255, 0),
                            -1
                        )

                    current_time = time.time()

                    if (
                        features is not None
                        and current_time - last_sample_time >= SAMPLE_INTERVAL
                    ):
                        writer.writerow(features + [gesture])
                        file.flush()

                        collected += 1
                        last_sample_time = current_time

                cv2.putText(
                    frame,
                    f"Gesture: {gesture}",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Samples: {collected}/{SAMPLES_PER_GESTURE}",
                    (15, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.imshow("VisionHand Data Collection", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    raise KeyboardInterrupt

    print("\nDataset collection completed successfully.")

except KeyboardInterrupt:
    print("\nCollection stopped.")

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()