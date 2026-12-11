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
    use_right_arm = True  # use right arm by default
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    cap = cv2.VideoCapture(0)
    counter = 0
    stage = None

    # thresholds
    ANGLE_DOWN = 90     # elbow bent
    ANGLE_UP = 160      # elbow extended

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

                if use_right_arm:
                    shoulder, elbow, wrist = 12, 14, 16
                else:
                    shoulder, elbow, wrist = 11, 13, 15

                def to_xy(idx):
                    return int(lm[idx].x * w), int(lm[idx].y * h)

                shoulder_pt = to_xy(shoulder)
                elbow_pt = to_xy(elbow)
                wrist_pt = to_xy(wrist)

                angle = calculate_angle(shoulder_pt, elbow_pt, wrist_pt)

                # rep logic
                if angle > ANGLE_UP:
                    stage = "up"
                if angle < ANGLE_DOWN and stage == "up":
                    stage = "down"
                    counter += 1

                # display
                cv2.putText(frame, f"Push-ups: {counter}",
                            (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
                cv2.putText(frame, f"Elbow angle: {int(angle)}",
                            (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            cv2.imshow("Push-Up Counter - Press Q to quit", frame)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
