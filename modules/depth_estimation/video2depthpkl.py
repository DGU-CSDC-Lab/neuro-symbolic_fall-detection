import os
import cv2
import torch
import numpy as np
import gzip
import pickle
import torch.nn.functional as F
import matplotlib

from Models.Depth_Anything.depth_anything_v2.dpt import DepthAnythingV2

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
INPUT_VIDEO_DIR = '/home/workspace/inputs/Dataset/blur_dataset'
OUTPUT_DEPTH_DIR = 'Output/Depth_pkl'
os.makedirs(OUTPUT_DEPTH_DIR, exist_ok=True)

TARGET_SIZE = (720, 1280)  # (height, width) HD 해상도

# Load the model
model_configs = {
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]}
}
model = DepthAnythingV2(**model_configs['vitb'])
model.load_state_dict(torch.load('/home/workspace/modules/depth_estimation/Models/Depth_Anything/checkpoints/depth_anything_v2_vitb.pth'))
model = model.to(DEVICE).eval()

def process_video_direct(video_path, depth_output_path):
    cap = cv2.VideoCapture(video_path)
    depth_list = []
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        with torch.no_grad():
            depth = model.infer_image(frame)

        depth_tensor = torch.tensor(depth).unsqueeze(0).unsqueeze(0).to(DEVICE)

        # HD 해상도로 PKL 파일 저장 
        depth_resized = F.interpolate(depth_tensor, size=TARGET_SIZE, mode='bilinear', align_corners=False)[0, 0]
        depth_list.append(depth_resized.cpu().numpy().astype(np.float16))

        frame_count += 1

    cap.release()

    with gzip.open(depth_output_path, 'wb') as f:
        pickle.dump(depth_list, f)

def process_all_videos(input_dir, depth_output_dir):
    video_files = [f for f in os.listdir(input_dir) if f.endswith(('.mp4', '.avi', '.mov'))]

    for video_file in video_files:
        video_path = os.path.join(input_dir, video_file)
        video_name = os.path.splitext(video_file)[0]
        depth_output_path = os.path.join(depth_output_dir, f"{video_name}_depth.pkl.gz")

        process_video_direct(video_path, depth_output_path)

if __name__ == "__main__":
    process_all_videos(INPUT_VIDEO_DIR, OUTPUT_DEPTH_DIR)