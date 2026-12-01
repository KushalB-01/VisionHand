import cv2
import mediapipe as mp
import joblib
import pyautogui

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from features import extract_features
from gesture_actions import GestureController


# -------------------------------
# LOAD TRAINED MODEL
# -------------------------------

model = joblib.load("models/gesture_model.pkl")

print("VisionHand model loaded successfully.")


# -------------------------------
# MEDIAPIPE INITIALIZATION
# -------------------------------

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
RunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

detector = HandLandmarker.create_from_options(options)


# -------------------------------
# INITIALIZE CONTROLLER
# -------------------------------

controller = GestureController()

confidence_threshold = 0.65

# Gesture stability settings
required_stable_frames = 4

candidate_gesture = None
candidate_count = 0
active_gesture = None

timestamp_ms = 0


# -------------------------------
# START WEBCAM
# -------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    detector.close()
    raise SystemExit


print("\nVisionHand started!")
print("--------------------------------")
print("T : Enable / Disable interaction")
print("Q : Quit application")
print("--------------------------------")
print("Computer interaction is OFF initially.\n")


# -------------------------------
# MAIN LOOP
# -------------------------------

try:

    while True:

        success, frame = cap.read()

        if not success:
            print("Unable to read webcam frame.")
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

        timestamp_ms += 33

        results = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        gesture = "No hand detected"
        confidence = 0.0
        action_status = "Waiting for hand"

        if results.hand_landmarks:

            landmarks = results.hand_landmarks[0]

            features = extract_features(landmarks)

            probabilities = model.predict_proba([features])[0]

            best_index = probabilities.argmax()

            predicted_gesture = model.classes_[best_index]

            confidence = probabilities[best_index]

            # -------------------------------
            # GESTURE STABILITY CHECK
            # -------------------------------

            if confidence >= confidence_threshold:

                if predicted_gesture == active_gesture:

                    # Current gesture remains stable
                    candidate_gesture = None
                    candidate_count = 0

                    gesture = active_gesture

                else:

                    # Check whether a new gesture
                    # is consistently detected

                    if predicted_gesture == candidate_gesture:

                        candidate_count += 1

                    else:

                        candidate_gesture = predicted_gesture
                        candidate_count = 1

                    # Confirm after consecutive frames
                    if candidate_count >= required_stable_frames:

                        active_gesture = candidate_gesture

                        candidate_gesture = None
                        candidate_count = 0

                        gesture = active_gesture

                    else:

                        gesture = "Uncertain"

            else:

                # Low confidence: stop actions temporarily
                candidate_gesture = None
                candidate_count = 0

                gesture = "Uncertain"

            # -------------------------------
            # DRAW HAND LANDMARKS
            # -------------------------------

            height, width, _ = frame.shape

            for landmark in landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1
                )

            # -------------------------------
            # EXECUTE COMPUTER INTERACTION
            # -------------------------------

            action_status = controller.process(
                gesture,
                landmarks
            )

        else:

            # Reset everything when hand disappears
            candidate_gesture = None
            candidate_count = 0
            active_gesture = None

            controller.no_hand_detected()

        # -------------------------------
        # DISPLAY INFORMATION
        # -------------------------------

        interaction_status = (
            "ON" if controller.enabled else "OFF"
        )

        cv2.putText(
            frame,
            f"VisionHand | Interaction: {interaction_status}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence:.2f}",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Action: {action_status}",
            (10, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Stable frames: {candidate_count}/{required_stable_frames}",
            (10, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            "T: Toggle Interaction | Q: Quit",
            (10, frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            "VisionHand - Computer Interaction",
            frame
        )

        # -------------------------------
        # KEYBOARD CONTROLS
        # -------------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord("t"):

            new_state = not controller.enabled

            controller.set_enabled(new_state)

            # Reset gesture confirmation state
            candidate_gesture = None
            candidate_count = 0
            active_gesture = None

            print(
                "Computer interaction:",
                "ENABLED" if new_state else "DISABLED"
            )

        elif key == ord("q"):
            break


except pyautogui.FailSafeException:

    print("\nPyAutoGUI safety stop triggered.")

finally:

    controller.set_enabled(False)

    cap.release()
    detector.close()

    cv2.destroyAllWindows()

    print("VisionHand stopped safely.")