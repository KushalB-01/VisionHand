import numpy as np


def calculate_distance(point1, point2):
    """
    Calculate Euclidean distance between two 2D landmarks.
    """

    p1 = np.array([point1.x, point1.y])
    p2 = np.array([point2.x, point2.y])

    return float(np.linalg.norm(p1 - p2))


def calculate_angle(point1, point2, point3):
    """
    Calculate the angle at point2 formed by three landmarks.
    """

    a = np.array([point1.x, point1.y])
    b = np.array([point2.x, point2.y])
    c = np.array([point3.x, point3.y])

    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator == 0:
        return 0.0

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


def extract_features(hand_landmarks):
    """
    Extract 13 geometric features from 21 MediaPipe hand landmarks.

    Feature order:
    1. Thumb angle
    2-5. Index, middle, ring, little finger angles
    6-9. Adjacent fingertip distances
    10-13. Wrist-to-fingertip distances
    """

    # Normalize distances using palm size.
    hand_size = calculate_distance(
        hand_landmarks[0],
        hand_landmarks[9]
    )

    if hand_size < 1e-6:
        return None

    # --------------------------------
    # 1. Joint Angles
    # --------------------------------

    thumb_angle = calculate_angle(
        hand_landmarks[2],
        hand_landmarks[3],
        hand_landmarks[4]
    )

    index_angle = calculate_angle(
        hand_landmarks[5],
        hand_landmarks[6],
        hand_landmarks[8]
    )

    middle_angle = calculate_angle(
        hand_landmarks[9],
        hand_landmarks[10],
        hand_landmarks[12]
    )

    ring_angle = calculate_angle(
        hand_landmarks[13],
        hand_landmarks[14],
        hand_landmarks[16]
    )

    little_angle = calculate_angle(
        hand_landmarks[17],
        hand_landmarks[18],
        hand_landmarks[20]
    )

    # --------------------------------
    # 2. Fingertip Distances
    # --------------------------------

    thumb_index = calculate_distance(
        hand_landmarks[4],
        hand_landmarks[8]
    ) / hand_size

    index_middle = calculate_distance(
        hand_landmarks[8],
        hand_landmarks[12]
    ) / hand_size

    middle_ring = calculate_distance(
        hand_landmarks[12],
        hand_landmarks[16]
    ) / hand_size

    ring_little = calculate_distance(
        hand_landmarks[16],
        hand_landmarks[20]
    ) / hand_size

    # --------------------------------
    # 3. Wrist-to-Fingertip Distances
    # --------------------------------

    index_reach = calculate_distance(
        hand_landmarks[0],
        hand_landmarks[8]
    ) / hand_size

    middle_reach = calculate_distance(
        hand_landmarks[0],
        hand_landmarks[12]
    ) / hand_size

    ring_reach = calculate_distance(
        hand_landmarks[0],
        hand_landmarks[16]
    ) / hand_size

    little_reach = calculate_distance(
        hand_landmarks[0],
        hand_landmarks[20]
    ) / hand_size

    # --------------------------------
    # 4. Final Feature Vector
    # --------------------------------

    features = [
        thumb_angle,
        index_angle,
        middle_angle,
        ring_angle,
        little_angle,

        thumb_index,
        index_middle,
        middle_ring,
        ring_little,

        index_reach,
        middle_reach,
        ring_reach,
        little_reach
    ]

    return features