import cv2
import numpy as np
import mediapipe as mp

# Calculate angle between 3 points
def calculate_angle(a, b, c):
    a = np.array(a)  # First point
    b = np.array(b)  # Mid point
    c = np.array(c)  # End point

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

def main():
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    cap = cv2.VideoCapture(0)
    counter = 0
    stage = None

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

                # Key landmarks
                shoulder = [lm[12].x * w, lm[12].y * h]
                elbow = [lm[14].x * w, lm[14].y * h]
                wrist = [lm[16].x * w, lm[16].y * h]
                hip = [lm[24].x * w, lm[24].y * h]
                nose = [lm[0].x * w, lm[0].y * h]

                # Arm angle (push-up motion)
                angle = calculate_angle(shoulder, elbow, wrist)

                # ----- FIX 1: Body horizontal check -----
                # Standing = shoulder & hip far apart vertically
                body_vert_dist = abs(shoulder[1] - hip[1])
                is_horizontal = body_vert_dist < h * 0.15   # must be relatively flat

                # ----- FIX 2: Ground proximity -----
                is_near_ground = nose[1] > h * 0.75 or hip[1] > h * 0.75

                # Only count if both conditions are met
                if is_horizontal and is_near_ground:
                    if angle < 90 and stage == "up":
                        stage = "down"
                    if angle > 150 and stage == "down":
                        stage = "up"
                        counter += 1

                # Display info
                cv2.putText(frame, f'Push-Ups: {counter}',
                            (50,100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)

                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            cv2.imshow("Push-Up Counter - Q to quit", frame)

            if cv2.waitKey(10) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
