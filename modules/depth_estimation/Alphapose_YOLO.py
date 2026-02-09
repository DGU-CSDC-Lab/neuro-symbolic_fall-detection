import os
import cv2
import time
import torch
import argparse
import numpy as np
import pickle
import gzip
import pandas as pd

from yolo11 import get_person_boxes_from_video
from PoseEstimateLoader import SPPE_FastPose
from fn import draw_single

from Tracker.BoTSORT.tracker.bot_sort import BoTSORT
from variable import get_sort_args

W = np.array(
[[ 4.86951065e-03, -1.58097866e-05, -1.03171512e-04],
 [-1.02322349e-03, -8.85339861e-04, -3.56839050e-03],
 [-3.22794723e+00, -2.63041147e+00,  5.08669456e+00]])

def load_depth_pkl(pkl_path):
    with gzip.open(pkl_path, 'rb') as f:
        return pickle.load(f)

def kpt2bbox(kpt, ex=20):
    """
    모든 keypoint (x, y)를 포함하는 바운딩 박스를 확장(ex)하여 계산.
    kpt: (N, 2) numpy 배열
    """
    return np.array((kpt[:, 0].min() - ex, kpt[:, 1].min() - ex,
                     kpt[:, 0].max() + ex, kpt[:, 1].max() + ex))
def create_folder(path):
    """
    Creates a new folder at the specified path if it doesn't already exist.
    """
    try:
        # Check if the folder already exists
        if not os.path.exists(path):
            os.makedirs(path)
            return path
        else:
            return path
    except Exception as e:
        return f"An error occurred: {e}"

def pose_estimation(image, box_list, pose_model):
    if not box_list:
        return []
    
    bboxes = torch.tensor([b["xyxy"] for b in box_list], dtype=torch.float32)
    confs = torch.tensor([b["conf"] for b in box_list], dtype=torch.float32)

    poses = pose_model.predict(image, bboxes, confs)

    results = []
    for ps in poses:
        kpts = ps['keypoints'].numpy()  # (N, 2)
        scores = ps['kp_score'].numpy()  # (N, )
        results.append((kpts,scores))

    return results

def get_movement_color(movement, threshold=280):
    """
    Returns a color based on the movement value.
    """
    if movement > threshold:
        return (0, 0, 255)  # Red
    else:
        return (0, 255, 0)  # Green

def compute_acceleration(all_skeletons, frame_count):
    accelerations = []
    for frame_idx in range(len(all_skeletons)):
        skeleton_acc = all_skeletons[max(0, frame_idx - frame_count + 1):frame_idx + 1]
        min_persons = min([len(f) for f in skeleton_acc])
        for person_idx in range(min_persons):
            person_kpts_change = [f[person_idx] for f in skeleton_acc if len(f) > person_idx]
            if len(person_kpts_change) >= 3:
                person_kpts_array = np.array(person_kpts_change)  # (T, 13, 2)
                velocities = np.diff(person_kpts_array, axis=0)   # (T-1, 13, 2)
                accels = np.diff(velocities, axis=0)              # (T-2, 13, 2)
                magnitudes = np.linalg.norm(accels, axis=2)       # (T-2, 13)
                avg_acceleration = np.mean(magnitudes)
            else:
                avg_acceleration = 0
            accelerations.append({
                "frame_index": frame_idx,
                "person_id": f"person_{person_idx}",
                "avg_acceleration": avg_acceleration
            })
    return accelerations

def compute_movement(all_skeletons, frame_count):
    movements = []
    for frame_idx in range(len(all_skeletons)):
        skeleton_acc = all_skeletons[max(0, frame_idx - frame_count + 1):frame_idx + 1]
        min_persons = min([len(f) for f in skeleton_acc])
        for person_idx in range(min_persons):
            person_kpts_change = [f[person_idx] for f in skeleton_acc if len(f) > person_idx]
            if len(person_kpts_change) >= 2:
                diffs = np.diff(np.array(person_kpts_change), axis=0)
                magnitudes = np.linalg.norm(diffs, axis=2)
                avg_movement = np.mean(magnitudes)
            else:
                avg_movement = 0
            movements.append({
                "frame_index": frame_idx,
                "person_id": f"person_{person_idx}",
                "avg_movement": avg_movement
            })
    return movements

def visualize_movement(image, pose_results, frame_movements):
    for m in frame_movements:
        person_id = int(m["person_id"].split("_")[1])
        avg_move = m["avg_movement"]

        if person_id < len(pose_results):
            kpts, _ = pose_results[person_id]
            bbox = kpt2bbox(kpts)
            x1, y1 = int(bbox[0]), int(bbox[1])
            color = get_movement_color(avg_move)

            cv2.putText(image, f"{m['person_id']} | Move: {avg_move:.2f}", (x1, y1 - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, color, 1)
    return image

def process_video(video_path, skl_pik_path, pose_model, boxes_per_frame, output_dir, depth_pkl_path):
    cap = cv2.VideoCapture(video_path)
    
    FPS, frame_count = 30, 30
    
    track_info_list = []
    movements = []
    all_keypoints = []
    all_skeletons = []
    neck_floor_distances = []

    if not cap.isOpened():
        print(f"Failed to open {video_path}")
        return
    
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    video_out_dir = create_folder(os.path.join(output_dir, video_name))
    skl_pkl_out_dir = create_folder(os.path.join(skl_pik_path, video_name))
    depth_pkl_path = os.path.join(args.depth_pkl_dir, video_name + '_depth.pkl.gz')
    depth_img = cv2.imread('mask_map.png', cv2.IMREAD_UNCHANGED)
    depth_maps = load_depth_pkl(depth_pkl_path)
    
    fps_time = time.time()
    frame_idx = 0
    total_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    bot_sort_args = get_sort_args()
    bot_sort_args.ablation = False
    bot_sort_args.mot20 = not bot_sort_args.fuse_score
    tracker = BoTSORT(bot_sort_args, FPS)

    depth_head_values = []
    depth_floor_values = []
    all_frame_neck_floor_dists =[]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = []
        skeletons = []

        image = frame.copy()
        depth_image = cv2.resize(frame, (1280, 720))
    
        box_list = boxes_per_frame[frame_idx]
        pose_results = pose_estimation(image, box_list, pose_model)

        # print(f"[Frame {frame_idx}] YOLO 탐지 수: {len(box_list)}, 자세 추정 성공 수: {len(pose_results)}")
        depth = depth_maps[frame_idx] # frame_idx 해당 프레임의 뎁스값값
        # 데이터 정규화화
        depth_norm = (depth - depth.min()) / (depth.max() - depth.min())
        depth_norm = 1.0 - depth_norm

        # # 바닥 이미지 시각화화
        # for cor_y in range(0, 720):
        #     for cor_x in range(0, 1280):
        #         df = int(depth_img[cor_y, cor_x][0])
        #         if df != 255:
        #             cv2.circle(image, (cor_x * 3, cor_y * 3), 3, (df, df, df), -1)

        frame_kpts = []
        
        frame_neck_floor_dists = []
        
        # 각 pose 결과에 대해 스켈레톤 시각화 및 바운딩 박스 그리기
        i = 0
        for kpts, scores in pose_results:
            # f_color = (60, 60, 60)
            # h_color = (128, 128, 128)
            #################################################################
            
            
            neck = np.expand_dims((kpts[1] + kpts[2]) / 2, axis=0)  # (1, 2)
            kpts_with_neck = np.vstack([kpts, neck])  # (14, 2)

            neck_score = np.array([(scores[1] + scores[2]) / 2])
            scores_with_neck = np.append(scores, neck_score)
            
            # 목의 이미지상에서의 x, y 좌표
            x, y = (kpts_with_neck[13][0] * (1280 / 3840)).astype(int), (kpts_with_neck[13][1] * (720 / 2160)).astype(int)
            depth_neck_value = depth_norm[y, x] 

            depth_neck_coor = np.array([x, y, depth_neck_value])
            neck_3d = depth_neck_coor @ W

            h_val = np.int32(depth_neck_value * 255)
            h_color = (h_val, h_val, h_val)

            _, Y_neck, _ = neck_3d

            ###

            frame_neck_floor_dists.append({
                "frame": frame_idx,
                "person": i,
                'y':Y_neck
            })
            

            floor_height = -2.7
            floor_th = 0.08
            if Y_neck - floor_height < floor_th:
                print(frame_idx, i, Y_neck, Y_neck - floor_height)
                image = draw_single(image, np.concatenate([kpts_with_neck, scores_with_neck.reshape(-1, 1)], axis=1), h_color=(0, 0, 255), radius=30)
       
            else:
                image = draw_single(image, np.concatenate([kpts_with_neck, scores_with_neck.reshape(-1, 1)], axis=1), h_color=(0, 255, 0), radius=30)
                image = draw_single(image, np.concatenate([kpts_with_neck, scores_with_neck.reshape(-1, 1)], axis=1), h_color=h_color)

            #################################################################


            # keypoints로부터 bounding box 계산 후 사각형 그리기
            bbox = kpt2bbox(kpts)
            conf = float(scores.mean())
            detections.append([*bbox, conf])
            skeletons.append([np.hstack((k, s)) for k, s in zip(kpts, scores)])
            image = cv2.rectangle(image, (int(bbox[0]), int(bbox[1])),
                                         (int(bbox[2]), int(bbox[3])), (0, 255, 0), 2)
        
            frame_kpts.append(
                {
                    "keypoints": kpts,
                    "scores": scores
                }
            )

            i += 1
        
        all_frame_neck_floor_dists.extend(frame_neck_floor_dists)
        detections = np.array(detections, dtype=np.float32)
        skeletons = np.array(skeletons, dtype=np.float32)
        all_skeletons.append(skeletons)
        
        # neck_floor_distances.append(min(frame_neck_floor_dists) if frame_neck_floor_dists else 255)

        tracks = tracker.update(detections, skeletons, frame)

        for track in tracks:
            tid = track.track_id
            bbox = track.tlbr
            skeleton = track.skeletons[-1]

            # bbox 정보 추출
            x1, y1, x2, y2 = map(int, bbox)

            # 트래킹 정보 저장
            track_info_list.append({
                "frame": frame_idx,
                "track_id": tid,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "num_keypoints": len(skeleton)
            })

            # 시각화
            image = cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 0), 2)
            # image = draw_single(image, np.array(skeleton), h_color=(0, 255, 0))

            # track_id 표시
            cv2.putText(image, f"ID: {tid}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # depth_head_values.append(depth_head)
        # depth_floor_values.append(depth_floor)
        all_keypoints.append(frame_kpts)

        # FPS 표시 및 결과 출력
        elapsed = time.time() - fps_time
        fps_time = time.time()

        cv2.putText(image, f"FPS: {1.0/elapsed:.2f}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        movements = compute_movement(all_skeletons, frame_count)
        accelerations = compute_acceleration(all_skeletons, frame_count)
        frame_movements = [m for m in movements if m["frame_index"] == frame_idx]
        visualize_movement(image, pose_results, frame_movements)

        save_path = os.path.join(video_out_dir, f"{str(frame_idx).zfill(6)}.png")
        cv2.imwrite(save_path, image)
        
        frame_idx += 1
    cap.release()
    cv2.destroyAllWindows()

    # 낙상 판단
    fall_flags = [0] * total_frame_count
    fall_start = -1
    for acc in accelerations:
        fidx = acc['frame_index']
        if acc['avg_acceleration'] > 50:
            if fall_start == -1:
                fall_start = fidx
        elif fall_start != -1:
            for check_idx in range(fidx, min(fidx + 3, len(neck_floor_distances))):
                if neck_floor_distances[check_idx] < 15:
                    for i in range(fall_start, check_idx + 2):
                        if i < len(fall_flags):
                            fall_flags[i] = 1
                    break
            fall_start = -1

    fall_df = pd.DataFrame({
        'video_name': [video_name + '.mp4'] * total_frame_count,
        'frame': list(range(total_frame_count)),
        'fall': fall_flags
    })

    df = pd.DataFrame(all_frame_neck_floor_dists)
    excel_path = os.path.join(video_out_dir, f"{video_name}_3d_Y_neck.xlsx")
    df.to_excel(excel_path, index=False)
    
    # 결과들을 엑셀 파일로 저장    
    fall_df.to_excel(os.path.join(video_out_dir, f"{video_name}_fall_result.xlsx"), index=False)

    df = pd.DataFrame(movements)
    excel_path = os.path.join(video_out_dir, f"{video_name}_skl_movement.xlsx")
    df.to_excel(excel_path, index=False)

    df = pd.DataFrame(track_info_list)
    excel_path = os.path.join(video_out_dir, f"{video_name}_track_info.xlsx")
    df.to_excel(excel_path, index=False)

    pkl_path = os.path.join(skl_pkl_out_dir, f"{video_name}_skeleton.pkl")
    with open(pkl_path, 'wb') as f:
        pickle.dump(all_keypoints, f)

def main(args):
    # Pose 모델 초기화
    def init_pose_model(pose_size):
        h, w = [int(s) for s in pose_size.split('x')]
        return SPPE_FastPose(args.pose_backbone, h, w, device=args.device)
    pose_model = init_pose_model(args.pose_input_size)
    
    video_exts = ['.mp4', '.avi', '.mov']
    video_files = [f for f in os.listdir(args.input_dir)
                   if os.path.splitext(f)[-1].lower() in video_exts]
    
    for video_file in video_files:
        video_path = os.path.join(args.input_dir, video_file)
        print(f"Processing {video_path}")
        boxes_per_frame = get_person_boxes_from_video(video_path)
        process_video(video_path, args.skl_pkl_dir , pose_model, boxes_per_frame, args.output_dir, args.depth_pkl_dir)
    
    
if __name__ == '__main__':
    INPUT_VIDEO_DIR = "Dataset/test_5/"  # 입력 데이터 경로
    OUTPUT_RESULT_DIR = "Output/3d_falldetect" # 출력 결과 경로
    SKL_PKL_DIR = "Dataset/skl_pkl"
    DEPTH_PKL_DIR = "Dataset/test_depthpkl"
    parser = argparse.ArgumentParser(description="Skeleton Extraction and Pose Estimation")
    parser.add_argument('--input_dir', default=None, 
                        help="Input folder path containing video files")
    parser.add_argument('--pose_input_size', type=str, default='288x160',
                        help="Pose model input size (e.g., '288x160')")
    parser.add_argument('--pose_backbone', type=str, default='resnet50',
                        help="Backbone for the SPPE FastPose model")
    parser.add_argument('--device', type=str, default='cuda',
                        help="Device: 'cpu' or 'cuda'")
    parser.add_argument('--output_dir',default=None,
                        help="Output results file folder path")
    parser.add_argument('--skl_pkl_dir',default=None,
                        help="skl file folder path")
    parser.add_argument('--depth_pkl_dir',default=None,
                        help="depth file folder path")
    args = parser.parse_args()
    
    args.input_dir = INPUT_VIDEO_DIR  # 비디오 파일 경로로 설정
    args.output_dir = OUTPUT_RESULT_DIR
    args.skl_pkl_dir = SKL_PKL_DIR
    args.depth_pkl_dir = DEPTH_PKL_DIR
    
    main(args)