# modules/detector.py

from ultralytics import YOLO
import cv2
import numpy as np

model = YOLO("yolo11n.pt")


def detect_object(image_path):
    results = model(image_path, conf=0.6)
    names = results[0].names
    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        return "Unknown"

    areas = []
    for box in boxes.xyxy:
        x1, y1, x2, y2 = box.tolist()
        area = (x2 - x1) * (y2 - y1)
        areas.append(area)

    largest_idx = int(np.argmax(areas))
    top_class_id = int(boxes.cls[largest_idx].item())
    confidence = float(boxes.conf[largest_idx].item())

    if confidence < 0.6:
        return "Unknown"

    label = names[top_class_id]
    return f"Image of {label.title()}"