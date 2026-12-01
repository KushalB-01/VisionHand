import cv2
import mediapipe as mp
import joblib
import numpy as np
import os

from collections import deque, Counter
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from features import extract_features


# =====================================
# CONFIGURATION
# =====================================

MODEL_PATH = "models/hand_landmarker.task"
CLASSIFIER_PATH = "models/gesture_model.pkl"

CONFIDENCE_THRESHOLD = 0.65
SMOOTHING_WINDOW = 7


# =====================================
# LOAD CLASSIFIER
# =====================================

if not os.path.exists(CLASSIFIER_PATH):
    raise FileNotFoundError("Gesture model not found. Train it first.")

model = joblib.load(CLASSIFIER_PATH)

print("Gesture model loaded.")
print("Classes:", model.classes_)


# =====================================
# MEDIAPIPE SETUP
# =====================================

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)


# =====================================
# WEBCAM SETUP
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    detector.close()
    raise RuntimeError("Could not open webcam.")


# =====================================
# PREDICTION SMOOTHING
# =====================================

prediction_history = deque(maxlen=SMOOTHING_WINDOW)

frame_timestamp = 0


# =====================================
# MAIN LOOP
# =====================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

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

        display_gesture = "No hand detected"
        confidence = 0.0

        if results.hand_landmarks:

            landmarks = results.hand_landmarks[0]

            features = extract_features(landmarks)

            # Draw landmarks
            for point in landmarks:

                x = int(point.x * frame.shape[1])
                y = int(point.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            if features is not None:

                probabilities = model.predict_proba(
                    [features]
                )[0]

                best_index = np.argmax(probabilities)

                predicted_gesture = model.classes_[best_index]

                confidence = probabilities[best_index]

                if confidence >= CONFIDENCE_THRESHOLD:

                    prediction_history.append(predicted_gesture)

                    display_gesture = Counter(
                        prediction_history
                    ).most_common(1)[0][0]

                else:

                    prediction_history.clear()
                    display_gesture = "Uncertain"

        else:

            prediction_history.clear()

        # =====================================
        # DISPLAY INFORMATION
        # =====================================

        cv2.rectangle(
            frame,
            (0, 0),
            (frame.shape[1], 110),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            frame,
            f"Gesture: {display_gesture}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence * 100:.1f}%",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Press Q to quit",
            (frame.shape[1] - 220, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            2
        )

        cv2.imshow(
            "VisionHand - Gesture Recognition",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

finally:

    cap.release()
    detector.close()
    cv2.destroyAllWindows()

    print("VisionHand stopped.")