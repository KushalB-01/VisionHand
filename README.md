# VisionHand
### Real-Time Hand Gesture Recognition & Computer Interaction System

VisionHand is a real-time computer interaction system that uses hand gestures to control basic computer operations through a webcam. It combines computer vision and machine learning to recognise hand gestures and translate them into actions such as cursor movement, scrolling, double-clicking and screenshots.

## Features

- Real-time hand detection and tracking.
- Recognition of five predefined hand gestures.
- Machine learning-based gesture classification.
- Cursor movement with smoothing.
- Proportional scrolling.
- Double-click interaction.
- Screenshot capture.
- Gesture stability verification.
- Live visual dashboard with recognition confidence and interaction status.

## Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy
- Pandas
- Scikit-learn
- Joblib
- PyAutoGUI
- Matplotlib

## Gesture Controls

| Hand Gesture | Computer Action |
|---|---|
| Open Palm | Move mouse cursor |
| Pinch | Double-click |
| Fist | Pause interaction |
| Peace | Scroll up/down |
| OK Peacock | Capture screenshot |

## How It Works

1. The webcam captures live video frames.
2. MediaPipe detects the hand and extracts 21 landmarks.
3. Geometric features are calculated from the landmarks.
4. A trained Random Forest classifier predicts the gesture.
5. Consecutive-frame confirmation helps stabilise gesture recognition.
6. PyAutoGUI executes the corresponding computer action.

## Model Evaluation

The gesture recognition model was evaluated using a separate dataset containing 500 fresh samples.

| Metric | Result |
|---|---:|
| Total Test Samples | 500 |
| Accuracy | 93.20% |
| Macro F1-score | 0.93 |

The model recognises five gesture classes: fist, OK peacock, open palm, peace and pinch.

## Project Structure

```text
VisionHand/
│
├── src/
│   ├── main.py
│   ├── hand_tracking.py
│   ├── features.py
│   ├── collect_data.py
│   ├── check_dataset.py
│   ├── train_model.py
│   ├── predict_gesture.py
│   ├── evaluate_model.py
│   └── gesture_actions.py
│
├── data/
│   ├── gestures.csv
│   ├── gestures_test.csv
│   └── confusion_matrix.png
│
├── models/
│   ├── hand_landmarker.task
│   └── gesture_model.pkl
│
├── screenshots/
│
└── README.md
```

## Installation and Execution

1. Clone or download the project.
2. Create and activate a Python virtual environment.
3. Install the required Python libraries.
4. Ensure the model files are available in the `models` directory.
5. Run the application:

```bash
python src/main.py
```

## Keyboard Controls

| Key | Function |
|---|---|
| T | Enable / Disable computer interaction |
| Q | Quit application |

Computer interaction is disabled by default. PyAutoGUI's failsafe is also enabled for emergency stopping.

## Future Scope

- Improve recognition under challenging lighting conditions.
- Expand the gesture dataset for better generalisation.
- Add support for additional custom gestures.
- Explore further accessibility-focused computer interactions.

---

**VisionHand — Making computer interaction more intuitive through hand gestures.**