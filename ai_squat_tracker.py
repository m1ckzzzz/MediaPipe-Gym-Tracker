import cv2
import numpy as np
import mediapipe as mp

def calculate_angle(a, b, c):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_angle))
    return angle

def main():
    use_right_leg = False  # set True to track right leg
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    cap = cv2.VideoCapture(0)
    counter = 0
    stage = None

    # thresholds for squat
    ANGLE_DOWN = 90    # knee bent
    ANGLE_UP = 170     # standing straight

    with mp_pose.Pose(min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                if use_right_leg:
                    hip, knee, ankle = 24, 26, 28
                else:
                    hip, knee, ankle = 23, 25, 27

                def to_xy(idx):
                    return int(lm[idx].x * w), int(lm[idx].y * h)

                hip_point = to_xy(hip)
                knee_point = to_xy(knee)
                ankle_point = to_xy(ankle)

                angle = calculate_angle(hip_point, knee_point, ankle_point)

                # count logic
                if angle > ANGLE_UP:
                    stage = "up"
                if angle < ANGLE_DOWN and stage == "up":
                    stage = "down"
                    counter += 1

                # draw
                cv2.putText(frame, f"Knee: {int(angle)} deg",
                            (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.putText(frame, f"Reps: {counter}",
                            (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            cv2.imshow("Squat Counter - Press Q to quit", frame)

            if cv2.waitKey(10) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()