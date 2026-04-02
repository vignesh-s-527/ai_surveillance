import cv2
import numpy as np
from ultralytics import YOLO

#LOAD YOLO
model = YOLO("yolov8n.pt")

# CAMERA 
cap = cv2.VideoCapture(0)

ret, prev_frame = cap.read()
prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)

FPS = 20
aggression_frames = 0
ALERT_TIME = 1.5

print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    alert_text = None

    # WEAPON DETECTION 
    weapon_detected = False
    results = model(frame, conf=0.2, stream=True)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            area = (x2 - x1) * (y2 - y1)
            if area < 1500:
                continue

            if label == "knife":
                weapon_detected = True
                alert_text = " KNIFE ALERT"
            elif label == "scissors":
                weapon_detected = True
                alert_text = " GUN / WEAPON ALERT"

            if weapon_detected:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, alert_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
                break

    # FIGHT DETECTION 
    if not weapon_detected:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        diff = cv2.absdiff(prev_gray, gray)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)

        motion_area = np.count_nonzero(thresh)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        aggressive = False
        for cnt in contours:
            if cv2.contourArea(cnt) < 1500:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w > 60 and h > 60:
                aggressive = True

        if aggressive and motion_area > 5000:
            aggression_frames += 1
        else:
            aggression_frames = 0

        if aggression_frames > FPS * ALERT_TIME:
            alert_text = " FIGHT ALERT"

        prev_gray = gray
    #fire detection

    #FINAL ALERT 
    if alert_text:
        cv2.putText(frame, alert_text, (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("AI Surveillance System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()