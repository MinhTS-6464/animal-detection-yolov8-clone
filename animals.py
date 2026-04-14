from ultralytics import YOLO
import cv2
import cvzone
import math

cap = cv2.VideoCapture(r"C:\Users\ASUS zenbook Q409\Desktop\Nhat_quang\test\7152831470321.mp4")  # video
#cap = cv2.VideoCapture(1)
model = YOLO(r"C:\Users\ASUS zenbook Q409\Desktop\Nhat_quang\train\train4\weights\best.pt")
classNames = list(model.names.values())

while True:
    success, img = cap.read()
    result = model(img, stream=True)
    for r in result:
        boxes = r.boxes
        for box in boxes:


            # bounding box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1
            bbox = int(x1), int(y1), int(w), int(h)
            cvzone.cornerRect(img, bbox)

            # confident
            conf = math.ceil((box.conf[0] * 100)) / 100
            print(conf)
            # cvzone.putTextRect(img, f'{conf}', (max(0, x1), max(40, y1)))

            # class name
            cls = int(box.cls[0])
            cvzone.putTextRect(img, f' {classNames[cls]} {conf}', (max(0, x1), max(40, y1)))
    img_resized = cv2.resize(img, (640, 480))
    cv2.imshow("Image", img_resized)
    if cv2.waitKey(20) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()