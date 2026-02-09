# yolo11.py
import os
import cv2
import torch
import torchvision
from ultralytics import YOLO

# 클래스 ID (COCO: 0 = person)
PERSON_CLASS_ID = 0

# YOLO 모델 로드
model = YOLO('Models/yolo11x.pt')  # 경로 변경 가능

def get_person_boxes_from_video(video_path, conf_thres=0.4, iou_thres=0.45):
    cap = cv2.VideoCapture(video_path)
    person_boxes_per_frame = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=conf_thres)[0]
        person_boxes = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id == PERSON_CLASS_ID:
                person_boxes.append({
                    "xyxy": box.xyxy[0],
                    "conf": float(box.conf[0])
                })

        # NMS
        if person_boxes:
            boxes_tensor = torch.tensor([b["xyxy"].tolist() for b in person_boxes])
            scores_tensor = torch.tensor([b["conf"] for b in person_boxes])
            keep_idx = torchvision.ops.nms(boxes_tensor, scores_tensor, iou_threshold=iou_thres)
            kept_boxes = [
                {
                    "xyxy": boxes_tensor[idx].tolist(),
                    "conf": scores_tensor[idx].item()
                }
                for idx in keep_idx
            ]
        else:
            kept_boxes = []

        person_boxes_per_frame.append(kept_boxes)

    cap.release()
    return person_boxes_per_frame
