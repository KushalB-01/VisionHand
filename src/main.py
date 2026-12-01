import cv2
import mediapipe as mp
import joblib
import pyautogui
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from features import extract_features
from gesture_actions import GestureController


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "models/gesture_model.pkl"
HAND_MODEL_PATH = "models/hand_landmarker.task"

CONFIDENCE_THRESHOLD = 0.65
REQUIRED_STABLE_FRAMES = 4

PANEL_WIDTH = 340
HEADER_HEIGHT = 65
FOOTER_HEIGHT = 45

# BGR colors
BG_COLOR = (25, 27, 32)
PANEL_COLOR = (35, 38, 45)
CARD_COLOR = (45, 49, 58)

CYAN = (185, 181, 28)
GREEN = (80, 210, 100)
RED = (70, 70, 230)
WHITE = (245, 245, 245)
GRAY = (170, 175, 185)
YELLOW = (0, 220, 255)


# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load(MODEL_PATH)

print("VisionHand model loaded successfully.")


# ==========================================
# MEDIAPIPE INITIALIZATION
# ==========================================

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=HAND_MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)


# ==========================================
# INITIALIZE CONTROLLER
# ==========================================

controller = GestureController()

candidate_gesture = None
candidate_count = 0
active_gesture = None

timestamp_ms = 0


# ==========================================
# HAND CONNECTIONS
# ==========================================

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ==========================================
# UI HELPER FUNCTIONS
# ==========================================

def draw_text(image, text, position, size=0.55,
              color=WHITE, thickness=1):

    cv2.putText(
        image,
        str(text),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        thickness,
        cv2.LINE_AA
    )


def draw_card(image, x, y, width, height, title):

    cv2.rectangle(
        image,
        (x, y),
        (x + width, y + height),
        CARD_COLOR,
        -1
    )

    draw_text(
        image,
        title,
        (x + 15, y + 25),
        0.42,
        GRAY
    )


def draw_hand(frame, landmarks):

    height, width, _ = frame.shape

    points = []

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # Draw connections
    for start, end in HAND_CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            GREEN,
            2,
            cv2.LINE_AA
        )

    # Draw landmarks
    for point in points:

        cv2.circle(
            frame,
            point,
            4,
            CYAN,
            -1,
            cv2.LINE_AA
        )

        cv2.circle(
            frame,
            point,
            5,
            WHITE,
            1,
            cv2.LINE_AA
        )


def draw_dashboard(
    camera_frame,
    gesture,
    confidence,
    action_status,
    interaction_enabled,
    candidate_count,
    hand_detected
):

    camera_height, camera_width, _ = camera_frame.shape

    dashboard_width = camera_width + PANEL_WIDTH

    dashboard_height = (
        camera_height
        + HEADER_HEIGHT
        + FOOTER_HEIGHT
    )

    dashboard = np.zeros(
        (dashboard_height, dashboard_width, 3),
        dtype=np.uint8
    )

    dashboard[:] = BG_COLOR

    # ======================================
    # HEADER
    # ======================================

    cv2.rectangle(
        dashboard,
        (0, 0),
        (dashboard_width, HEADER_HEIGHT),
        PANEL_COLOR,
        -1
    )

    draw_text(
        dashboard,
        "VISIONHAND",
        (20, 40),
        0.95,
        CYAN,
        2
    )

    draw_text(
        dashboard,
        "REAL-TIME GESTURE CONTROL",
        (235, 38),
        0.45,
        GRAY
    )

    # ======================================
    # CAMERA SECTION
    # ======================================

    camera_y = HEADER_HEIGHT

    dashboard[
        camera_y:camera_y + camera_height,
        0:camera_width
    ] = camera_frame

    # Camera label
    cv2.rectangle(
        dashboard,
        (10, camera_y + 10),
        (170, camera_y + 42),
        PANEL_COLOR,
        -1
    )

    draw_text(
        dashboard,
        "LIVE CAMERA",
        (20, camera_y + 32),
        0.48,
        WHITE
    )

    # ======================================
    # CONTROL PANEL
    # ======================================

    panel_x = camera_width

    cv2.rectangle(
        dashboard,
        (panel_x, camera_y),
        (dashboard_width, camera_y + camera_height),
        PANEL_COLOR,
        -1
    )

    x = panel_x + 18
    card_width = PANEL_WIDTH - 36

    # --------------------------------------
    # INTERACTION STATUS
    # --------------------------------------

    draw_card(
        dashboard,
        x, 85,
        card_width, 75,
        "COMPUTER INTERACTION"
    )

    status_text = (
        "ENABLED" if interaction_enabled else "DISABLED"
    )

    status_color = (
        GREEN if interaction_enabled else RED
    )

    draw_text(
        dashboard,
        status_text,
        (x + 15, 143),
        0.8,
        status_color,
        2
    )

    # --------------------------------------
    # DETECTED GESTURE
    # --------------------------------------

    draw_card(
        dashboard,
        x, 175,
        card_width, 85,
        "DETECTED GESTURE"
    )

    display_gesture = gesture.replace("_", " ").upper()

    if gesture == "No hand detected":
        gesture_color = GRAY
    elif gesture == "Uncertain":
        gesture_color = YELLOW
    else:
        gesture_color = CYAN

    draw_text(
        dashboard,
        display_gesture,
        (x + 15, 225),
        0.65,
        gesture_color,
        2
    )

    # --------------------------------------
    # CONFIDENCE
    # --------------------------------------

    draw_card(
        dashboard,
        x, 275,
        card_width, 100,
        "RECOGNITION CONFIDENCE"
    )

    draw_text(
        dashboard,
        f"{confidence * 100:.1f}%",
        (x + 15, 330),
        0.75,
        WHITE,
        2
    )

    bar_x = x + 15
    bar_y = 345
    bar_width = card_width - 30
    bar_height = 12

    cv2.rectangle(
        dashboard,
        (bar_x, bar_y),
        (bar_x + bar_width, bar_y + bar_height),
        BG_COLOR,
        -1
    )

    filled_width = int(
        bar_width * max(0, min(1, confidence))
    )

    if filled_width > 0:

        cv2.rectangle(
            dashboard,
            (bar_x, bar_y),
            (bar_x + filled_width, bar_y + bar_height),
            GREEN,
            -1
        )

    # --------------------------------------
    # CURRENT ACTION
    # --------------------------------------

    draw_card(
        dashboard,
        x, 390,
        card_width, 85,
        "CURRENT ACTION"
    )

    action_display = action_status

    if len(action_display) > 31:
        action_display = action_display[:28] + "..."

    draw_text(
        dashboard,
        action_display,
        (x + 15, 445),
        0.43,
        WHITE
    )

    # --------------------------------------
    # GESTURE STABILITY
    # --------------------------------------

    draw_card(
        dashboard,
        x, 490,
        card_width, 65,
        "GESTURE STABILITY"
    )

    draw_text(
        dashboard,
        f"{candidate_count}/{REQUIRED_STABLE_FRAMES} frames",
        (x + 15, 535),
        0.55,
        CYAN
    )

    # --------------------------------------
    # GESTURE MAPPING
    # --------------------------------------

    draw_card(
        dashboard,
        x, 570,
        card_width, 105,
        "GESTURE CONTROLS"
    )

    controls = [
        "Open Palm  -  Move Cursor",
        "Pinch      -  Double Click",
        "Fist       -  Pause",
        "Peace      -  Scroll",
        "Peacock    -  Screenshot"
    ]

    for i, text in enumerate(controls):

        draw_text(
            dashboard,
            text,
            (x + 12, 602 + i * 15),
            0.34,
            WHITE
        )

    # ======================================
    # FOOTER
    # ======================================

    footer_y = dashboard_height - FOOTER_HEIGHT

    cv2.rectangle(
        dashboard,
        (0, footer_y),
        (dashboard_width, dashboard_height),
        BG_COLOR,
        -1
    )

    draw_text(
        dashboard,
        "T : Toggle Interaction",
        (20, footer_y + 28),
        0.48,
        WHITE
    )

    draw_text(
        dashboard,
        "Q : Quit Application",
        (260, footer_y + 28),
        0.48,
        WHITE
    )

    return dashboard


# ==========================================
# START WEBCAM
# ==========================================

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


# ==========================================
# MAIN LOOP
# ==========================================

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

        hand_detected = bool(results.hand_landmarks)

        if hand_detected:

            landmarks = results.hand_landmarks[0]

            features = extract_features(landmarks)

            if features is not None:

                probabilities = model.predict_proba(
                    [features]
                )[0]

                best_index = probabilities.argmax()

                predicted_gesture = model.classes_[best_index]

                confidence = float(probabilities[best_index])

                # ------------------------------
                # GESTURE STABILITY
                # ------------------------------

                if confidence >= CONFIDENCE_THRESHOLD:

                    if predicted_gesture == active_gesture:

                        candidate_gesture = None
                        candidate_count = 0

                        gesture = active_gesture

                    else:

                        if predicted_gesture == candidate_gesture:

                            candidate_count += 1

                        else:

                            candidate_gesture = predicted_gesture
                            candidate_count = 1

                        if candidate_count >= REQUIRED_STABLE_FRAMES:

                            active_gesture = candidate_gesture

                            candidate_gesture = None
                            candidate_count = 0

                            gesture = active_gesture

                        else:

                            gesture = "Uncertain"

                else:

                    candidate_gesture = None
                    candidate_count = 0

                    gesture = "Uncertain"

            else:

                gesture = "Uncertain"

            # Draw hand skeleton
            draw_hand(frame, landmarks)

            # Execute computer interaction
            action_status = controller.process(
                gesture,
                landmarks
            )

        else:

            candidate_gesture = None
            candidate_count = 0
            active_gesture = None

            controller.no_hand_detected()

        # ======================================
        # BUILD DASHBOARD
        # ======================================

        dashboard = draw_dashboard(
            frame,
            gesture,
            confidence,
            action_status,
            controller.enabled,
            candidate_count,
            hand_detected
        )

        cv2.imshow(
            "VisionHand - Control Dashboard",
            dashboard
        )

        # ======================================
        # KEYBOARD CONTROLS
        # ======================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("t"):

            new_state = not controller.enabled

            controller.set_enabled(new_state)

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