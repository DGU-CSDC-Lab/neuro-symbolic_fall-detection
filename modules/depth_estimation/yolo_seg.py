# segment.py
import os
import cv2
import numpy as np
import pickle
import gzip
import torch
import re
from Models.segment_anything import sam_model_registry, SamPredictor
from yolo11 import get_person_boxes_from_video

# SAM 설정
sam_checkpoint = "Models/sam_vit_h_4b8939.pth"
sam_model_type = "vit_h"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sam = sam_model_registry[sam_model_type](checkpoint=sam_checkpoint)
sam.to(device)
sam_predictor = SamPredictor(sam)

# 기본 설정
TARGET_SAVE_SIZE = (720, 1280)

def segmentnpkl_with_yolo(input_video_dir, output_pkl_dir):
    os.makedirs(output_pkl_dir, exist_ok=True)

    for video_file in os.listdir(input_video_dir):
        if not video_file.endswith((".mp4", ".avi", ".mov")):
            continue

        video_path = os.path.join(input_video_dir, video_file)
        video_name = os.path.splitext(video_file)[0]
        output_pkl_path = os.path.join(output_pkl_dir, f"{video_name}_seg.pkl.gz")

        boxes_per_frame = get_person_boxes_from_video(video_path)

        cap = cv2.VideoCapture(video_path)
        frame_idx = 0
        all_person_frames = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame_idx >= len(boxes_per_frame):
                break

            boxes = boxes_per_frame[frame_idx]
            person_frame_list = []

            if boxes:
                sam_predictor.set_image(frame)

                for box in boxes:
                    x1, y1, x2, y2 = map(int, box['xyxy'])
                    input_box = np.array([x1, y1, x2, y2])
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    point_coords = np.array([[center_x, center_y]])
                    point_labels = np.array([1])

                    masks, scores, _ = sam_predictor.predict(
                        box=input_box,
                        point_coords=point_coords,
                        point_labels=point_labels,
                        multimask_output=True
                    )

                    best_mask = masks[np.argmax(scores)].astype(np.uint8)
                    masked_img = cv2.bitwise_and(frame, frame, mask=best_mask)
                    bg_removed = np.zeros_like(frame)
                    bg_removed[best_mask.astype(bool)] = masked_img[best_mask.astype(bool)]
                    resized = cv2.resize(bg_removed, (TARGET_SAVE_SIZE[1], TARGET_SAVE_SIZE[0]))

                    person_frame_list.append(resized.astype(np.uint8))

            all_person_frames.append(person_frame_list)
            frame_idx += 1

        cap.release()

        with gzip.open(output_pkl_path, 'wb') as f:
            pickle.dump(all_person_frames, f)

def seg_pkl2img(input_pkl_dir, output_img_dir, target_size):
    os.makedirs(output_img_dir, exist_ok=True)

    for file_name in os.listdir(input_pkl_dir):
        if not file_name.endswith(".pkl.gz"):
            continue

        base_name = os.path.splitext(os.path.splitext(file_name)[0])[0]
        input_path = os.path.join(input_pkl_dir, file_name)
        output_dir = os.path.join(output_img_dir, base_name)
        os.makedirs(output_dir, exist_ok=True)

        with gzip.open(input_path, 'rb') as f:
            all_person_frames = pickle.load(f)

        for frame_idx, person_list in enumerate(all_person_frames):
            for person_id, person_img in enumerate(person_list):
                person_dir = os.path.join(output_dir, f"person{person_id:02d}")
                os.makedirs(person_dir, exist_ok=True)

                resized = cv2.resize(person_img, (target_size[1], target_size[0]))
                out_path = os.path.join(person_dir, f"frame_{frame_idx:04d}.png")
                cv2.imwrite(out_path, resized)

def seg_img2pkl(input_img_dir, output_pkl_dir):   
    os.makedirs(output_pkl_dir, exist_ok=True)

    if not os.path.isdir(input_img_dir):
        print(f"Error: Input directory not found: {input_img_dir}")
        return

    # input_img_dir 아래의 각 비디오 이름별 디렉토리 순회
    for folder_name in os.listdir(input_img_dir):
        folder_path = os.path.join(input_img_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue

        # 프레임 인덱스를 키로, {person_id: image} 딕셔너리를 값으로 가짐
        frames_data = {}
        max_frame_idx = -1
        person_folders = sorted([p for p in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, p)) and p.startswith('person')])

        if not person_folders:
             print(f"  No 'personXX' directories found in {folder_path}. Skipping.")
             continue

        # 각 person 폴더 순회
        for person_folder in person_folders:
            person_folder_path = os.path.join(folder_path, person_folder)

            # person_id 추출 (예: 'person01' -> 1)
            try:
                # 정규 표현식을 사용하여 숫자 부분만 추출
                person_id_match = re.search(r'person(\d+)', person_folder)
                if not person_id_match:
                    continue
                person_id = int(person_id_match.group(1))
            except ValueError:
                print(f"  Invalid person ID format in directory name: {person_folder}. Skipping.")
                continue

            # person 폴더 내의 프레임 이미지 파일 순회 (파일 이름 순 정렬)
            img_files = sorted([f for f in os.listdir(person_folder_path) if f.startswith('frame_') and f.endswith('.png')])

            for img_file in img_files:
                # frame_idx 추출 (예: 'frame_0123.png' -> 123)
                try:
                    frame_idx_match = re.search(r'frame_(\d+)\.png', img_file)
                    if not frame_idx_match:
                         continue
                    frame_idx = int(frame_idx_match.group(1))
                except ValueError:
                    continue

                img_path = os.path.join(person_folder_path, img_file)
                img = cv2.imread(img_path)

                if img is None:
                    continue

                # 해당 프레임 인덱스가 처음 나타나면 내부 딕셔너리 생성
                if frame_idx not in frames_data:
                    frames_data[frame_idx] = {}

                # person_id를 키로 사용하여 이미지 저장
                frames_data[frame_idx][person_id] = img.astype(np.uint8)

                # 최대 프레임 인덱스 업데이트
                if frame_idx > max_frame_idx:
                    max_frame_idx = frame_idx

        all_person_frames = []
        if max_frame_idx >= 0: # 유효한 프레임 데이터가 있는 경우
            for f_idx in range(max_frame_idx + 1):
                if f_idx in frames_data:
                    # 해당 프레임의 person 데이터를 person_id 순으로 정렬하여 리스트 생성
                    frame_persons_dict = frames_data[f_idx]
                    # person_id로 키를 정렬하고 해당 이미지를 리스트에 추가
                    person_list_for_frame = [frame_persons_dict[pid] for pid in sorted(frame_persons_dict.keys())]
                    all_person_frames.append(person_list_for_frame)
                else:
                    # 해당 프레임 인덱스에 대한 데이터가 없으면 빈 리스트 추가
                    all_person_frames.append([])
        else:
             print(f"  No valid frame data found for {folder_name}.")

        # pkl.gz 파일로 저장
        output_pkl_filename = f"{folder_name}.pkl.gz" # 또는 f"{folder_name}_seg.pkl.gz"
        output_pkl_path = os.path.join(output_pkl_dir, output_pkl_filename)

        try:
            with gzip.open(output_pkl_path, 'wb') as f:
                # 수정된 순서의 리스트를 저장
                pickle.dump(all_person_frames, f)
        except Exception as e:
            print(f"  Error saving pkl file {output_pkl_path}: {e}")


if __name__ == "__main__":
    INPUT_VIDEO_DIR = "Dataset/video"
    OUTPUT_PKL_DIR = "Output/seg_pkl"
    OUTPUT_IMG_DIR = "Output/seg_pkl2img"
    OUTPUT_IMG2PKL_DIR = "Output/seg_img2pkl_5"

    # segmentnpkl_with_yolo(INPUT_VIDEO_DIR, OUTPUT_PKL_DIR)

    seg_pkl2img(OUTPUT_PKL_DIR, OUTPUT_IMG_DIR, TARGET_SAVE_SIZE)

    # seg_img2pkl(OUTPUT_IMG_DIR, OUTPUT_IMG2PKL_DIR)
