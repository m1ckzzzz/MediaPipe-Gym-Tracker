import cv2
import numpy as np
import mediapipe as mp

def main():
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    cap = cv2.VideoCapture(0)
    counter = 0
    stage = None  # 'open' or 'closed'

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

                # keypoints
                left_wrist = (lm[15].x * w, lm[15].y * h)
                right_wrist = (lm[16].x * w, lm[16].y * h)
                left_ankle = (lm[27].x * w, lm[27].y * h)
                right_ankle = (lm[28].x * w, lm[28].y * h)
                left_shoulder = (lm[11].x * w, lm[11].y * h)
                right_shoulder = (lm[12].x * w, lm[12].y * h)

                # conditions
                hands_up = (left_wrist[1] < left_shoulder[1]) and (right_wrist[1] < right_shoulder[1])
                hands_down = (left_wrist[1] > left_shoulder[1]) and (right_wrist[1] > right_shoulder[1])

                foot_distance = abs(left_ankle[0] - right_ankle[0])
                feet_apart = foot_distance > w * 0.25   # adjust sensitivity
                feet_together = foot_distance < w * 0.15

                # rep logic
                if hands_up and feet_apart:
                    stage = "open"
                if hands_down and feet_together and stage == "open":
                    stage = "closed"
                    counter += 1

                # display
                cv2.putText(frame, f"Jumping Jacks: {counter}",
                            (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            cv2.imshow("Jumping Jack Counter - Press Q to quit", frame)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
