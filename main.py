import cv2
from ultralytics import YOLO
from playsound import playsound
import time

print("Loading YOLO model...")

model = YOLO("yolov8n.pt")

print("Starting camera...")

cap = cv2.VideoCapture(0)

last_alert_time = 0

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera error")
        break

    results = model(frame)

    annotated_frame = results[0].plot()

    for r in results:
        for box in r.boxes:

            class_id = int(box.cls[0])
            label = model.names[class_id]

            # 📱 phone detection
            if label == "cell phone":

                if time.time() - last_alert_time > 3:

                    print("WARNING: PHONE DETECTED")
                    playsound("audio/phone_warning.mp3")

                    last_alert_time = time.time()

            # 🚗 object near
            if label == "car":

                if time.time() - last_alert_time > 3:

                    print("WARNING: OBJECT CLOSE")
                    playsound("audio/object_warning.mp3")

                    last_alert_time = time.time()

    cv2.imshow("Drive Guard AI", annotated_frame)

    # اضغط ESC للخروج
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()