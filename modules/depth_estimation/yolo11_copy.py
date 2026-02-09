import os
import cv2
import pandas as pd
from glob import glob
import torch
import torchvision

from ultralytics import YOLO

model = YOLO('Models/yolo11x.pt')  # Load a model

INPUT_VIDEO_DIR = 'Dataset/test_'
OUTPUT_DIR = 'Output/yolo_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

PERSON_CLASS_ID = 0

video_paths = glob(os.path.join(INPUT_VIDEO_DIR, '*.mp4'))

for video_path in video_paths:
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    cap = cv2.VideoCapture(video_path)

    save_dir = os.path.join(OUTPUT_DIR, f"{video_name}")
    os.makedirs(save_dir, exist_ok=True)
    all_data = []

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 탐지 수행
        results = model(frame, conf=0.4)[0]

        # for box in results.boxes:
        #     x1, y1, x2, y2 = map(int, box.xyxy[0])
        #     score = float(box.conf[0])
        #     cls_id = int(box.cls[0])

        #     if cls_id == PERSON_CLASS_ID:  # 사람만
        #         # 바운딩 박스 시각화
        #         label = f"{score:.2f}"
        #         cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        #         cv2.putText(frame, label, (x1, y1 - 10),
        #                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        #         # 결과 저장 리스트에 추가
        #         all_data.append({
        #             "frame": frame_idx,
        #             "x1": x1,
        #             "y1": y1,
        #             "x2": x2,
        #             "y2": y2,
        #             "score": round(score, 4)
        #         })

        person_boxes = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id == PERSON_CLASS_ID:
                person_boxes.append({
                    "xyxy": box.xyxy[0],
                    "conf": float(box.conf[0])
                })

        # NMS 적용
        if person_boxes:
            boxes_tensor = torch.tensor([b["xyxy"].tolist() for b in person_boxes])
            scores_tensor = torch.tensor([b["conf"] for b in person_boxes])

            keep_idx = torchvision.ops.nms(boxes_tensor, scores_tensor, iou_threshold=0.45)

            for idx in keep_idx:
                box = boxes_tensor[idx].tolist()
                score = scores_tensor[idx].item()
                x1, y1, x2, y2 = map(int, box)

                # 바운딩 박스 시각화
                label = f"{score:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # 결과 저장 리스트에 추가
                all_data.append({
                    "frame": frame_idx,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "score": round(score, 4)
                })

        # 시각화 이미지 저장
        frame_save_path = os.path.join(save_dir, f"{video_name}_frame_{frame_idx:05d}.jpg")
        cv2.imwrite(frame_save_path, frame)
        frame_idx += 1

    cap.release()

    # Excel 저장
    df = pd.DataFrame(all_data)
    xlsx_path = os.path.join(save_dir, f"{video_name}_bboxes.xlsx")
    df.to_excel(xlsx_path, index=False)