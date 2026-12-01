import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from features import extract_features


# -------------------------
# 1. Model Setup
# -------------------------

MODEL_PATH = "models/hand_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)


# -------------------------
# 2. Open Webcam
# -------------------------

cap = cv2.VideoCapture(0)

frame_timestamp = 0


# -------------------------
# 3. Main Loop
# -------------------------

while True:

    success, frame = cap.read()

    if not success:
        print("Failed to read frame")
        break

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Convert to MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Detect hand landmarks
    frame_timestamp += 1

    results = detector.detect_for_video(
        mp_image,
        frame_timestamp
    )

    # Reset variables for each frame
    features = None
    world_landmarks = None

    # -------------------------
    # 4. Process Hand
    # -------------------------

    if results.hand_landmarks:

        hand_landmarks = results.hand_landmarks[0]

        # Extract features
        features = extract_features(hand_landmarks)

        # Get 3D world landmarks
        if results.hand_world_landmarks:

            world_landmarks = results.hand_world_landmarks[0]

        # Draw 21 landmarks
        for landmark in hand_landmarks:

            x = int(landmark.x * frame.shape[1])
            y = int(landmark.y * frame.shape[0])

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )

    # -------------------------
    # 5. Display Webcam
    # -------------------------

    cv2.imshow(
        "VisionHand",
        frame
    )

    # -------------------------
    # 6. Keyboard Controls
    # -------------------------

    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == ord("q"):
        break

    # Print landmark coordinates
    if key == ord("p"):

        print("\n========== 2D LANDMARKS ==========")

        if results.hand_landmarks:

            for i in [0, 4, 8, 12, 16, 20]:

                point = results.hand_landmarks[0][i]

                print(
                    f"Landmark {i}: "
                    f"X={point.x:.4f}, "
                    f"Y={point.y:.4f}"
                )

        else:
            print("No hand detected.")

        print("\n========== 3D WORLD LANDMARKS ==========")

        if world_landmarks is not None:

            for i in [0, 4, 8, 12, 16, 20]:

                point = world_landmarks[i]

                print(
                    f"Landmark {i}: "
                    f"X={point.x:.4f}, "
                    f"Y={point.y:.4f}, "
                    f"Z={point.z:.4f}"
                )

        else:
            print("World landmarks not available.")

        print("\n========== FEATURES ==========")

        if features is not None:
            print(features)
        else:
            print("Features not available.")


# -------------------------
# 7. Cleanup
# -------------------------

cap.release()
detector.close()
cv2.destroyAllWindows()
