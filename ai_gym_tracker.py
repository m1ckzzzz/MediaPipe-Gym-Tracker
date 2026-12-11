
import cv2
import numpy as np
import mediapipe as mp

# --- Utility: angle between three points (in degrees) ---
def calculate_angle(a, b, c):
    """
    Returns the angle ABC (at point b) in degrees.
    a, b, c are (x, y) coordinates in pixels.
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    # Compute angle using arctan2 of the 2D vectors
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    # Clamp to avoid numerical issues
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_angle))
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def main():
    # Settings
    use_right_arm = False  # set True to track right arm instead
    min_detection_confidence = 0.5
    min_tracking_confidence = 0.5

    # MediaPipe Pose setup
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    mp_pose = mp.solutions.pose

    # Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try a different index (e.g., 1) or check camera permissions.")

    counter = 0
    stage = None  # 'down' -> 'up' completes one rep

    # Angle thresholds for bicep curl
    ANGLE_DOWN = 160  # arm extended
    ANGLE_UP = 35     # arm fully flexed

    with mp_pose.Pose(
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
        model_complexity=1) as pose:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame; exiting.")
                break

            # Mirror for a natural selfie view
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Convert to RGB
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False

            results = pose.process(image_rgb)

            image_bgr = frame
            image_bgr.flags.writeable = True

            angle_display = None

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                # Select left or right side indices
                if use_right_arm:
                    shoulder_idx, elbow_idx, wrist_idx = 12, 14, 16
                else:
                    shoulder_idx, elbow_idx, wrist_idx = 11, 13, 15

                # Convert normalized landmarks to pixel coordinates
                def to_xy(idx):
                    return int(lm[idx].x * w), int(lm[idx].y * h)

                shoulder = to_xy(shoulder_idx)
                elbow = to_xy(elbow_idx)
                wrist = to_xy(wrist_idx)

                # Compute elbow angle
                angle = calculate_angle(shoulder, elbow, wrist)
                angle_display = int(round(angle))

                # Rep counting state machine
                if angle > ANGLE_DOWN:
                    stage = 'down'
                if angle < ANGLE_UP and stage == 'down':
                    stage = 'up'
                    counter += 1

                # Progress bar (maps angle to a vertical bar)
                bar = int(np.interp(angle, [ANGLE_UP, ANGLE_DOWN], [h-100, 100]))
                percentage = int(np.interp(angle, [ANGLE_UP, ANGLE_DOWN], [100, 0]))

                # Draw progress bar
                cv2.rectangle(image_bgr, (30, 100), (60, h-100), (255, 255, 255), 2)
                cv2.rectangle(image_bgr, (30, bar), (60, h-100), (255, 255, 255), -1)
                cv2.putText(image_bgr, f'{percentage} %', (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Draw landmarks
                mp_drawing.draw_landmarks(
                    image_bgr,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())

                # Angle text near elbow
                ex, ey = elbow
                cv2.putText(image_bgr, str(angle_display),
                            (ex - 20, ey - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # Header: counter
            cv2.rectangle(image_bgr, (0, 0), (200, 70), (0, 0, 0), -1)
            cv2.putText(image_bgr, 'Reps', (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(image_bgr, str(counter), (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3)

            if angle_display is not None:
                cv2.putText(image_bgr, f'Elbow: {angle_display} deg', (210, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow('AI Gym Tracker (MediaPipe + OpenCV) - Press Q to Quit', image_bgr)

            # Exit
            if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
