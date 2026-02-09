import cv2
import os

def save_specific_frame(video_path, output_dir, target_frame_idx):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("영상을 열 수 없습니다.")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if target_frame_idx >= total_frames:
        print(f"요청한 프레임 번호가 전체 프레임 수({total_frames})를 초과했습니다.")
        return

    # 타겟 프레임으로 이동
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
    ret, frame = cap.read()
    if ret:
        os.makedirs(output_dir, exist_ok=True)
        frame_filename = os.path.join(output_dir, f"frame_{target_frame_idx:05d}.png")
        cv2.imwrite(frame_filename, frame)
        print(f"{target_frame_idx}번째 프레임을 저장했습니다: {frame_filename}")
    else:
        print(f"{target_frame_idx}번째 프레임을 읽을 수 없습니다.")

    cap.release()

# 예시 사용법
video_path = "Dataset/test_/Falldown_44.mp4"
output_dir = "output_frame"
target_frame_idx = 9  # 저장할 프레임 번호
save_specific_frame(video_path, output_dir, target_frame_idx)
