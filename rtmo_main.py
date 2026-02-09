import sys
sys.path.insert(0, "modules/poseEstimation/mmlab")
sys.path.insert(0, "modules/tracker")
sys.path.insert(0, "modules/HAR")
sys.path.insert(0, "modules/MOT")
sys.path.insert(0, "inputs")
import os

import copy
import cv2
import torch
import numpy as np
import time
import atexit
from datetime import datetime

from modules.tracker.BoTSORT.tracker.bot_sort import BoTSORT
from utils.logger import get_logger
import utils.draw_bbox_skeleton as draw_bbox_skeleton 
from modules.HAR.fall_detector import FalldownDetector
from inputs.configs.variable import get_root_args, get_sort_args, get_debug_args
import modules.pose_estimation.mmlab.rtmo as rtmo
from utils.WorkbookHandler import *

def main():
    # 출력 로그 설정
    logger = get_logger(name= '[RUN]', console= False, file= False)

    # 루트 인자 및 기타 인자 설정
    args = get_root_args()
    bot_sort_args = get_sort_args()
    bot_sort_args.ablation = False
    bot_sort_args.mot20 = not bot_sort_args.fuse_score
    debug_args = get_debug_args()

    # 자세 추정 모델
    inferencer, init_args, call_args, display_alias = rtmo.get_model()

    m_name = "depth" #stgcn / depth
    gt_path = '/home/workspace/inputs/Dataset/test_50/GT.xlsx'
    vid_dir = '/home/workspace/inputs/Dataset/test_50'

    wbh = WorkbookHandler(gt_path, model_name=m_name)

    print("탐지방법:", m_name)

    now = datetime.now()
    timestamp = str(now).replace(" ", "").replace(":", "-").replace(".", "-")

    #비디오 데이터 입력 및 처리
#####################################################################################
    import natsort
    import glob
    vtypes = ['*.mp4', '*.avi']
    video_list = []
    for vt in vtypes:
        video_list.extend(glob.glob(os.path.join(vid_dir, vt)))
    video_list = natsort.natsorted(video_list)

    # ✅ 여기서 영상 개수 체크
    num_videos = len(video_list)
    print(f"총 {num_videos}개 영상 로드됨")
    logger.info(f"총 {num_videos}개 영상 로드됨: {video_list}")

    for i in range(len(video_list)):
        vid_path = video_list[i]
        filename_with_ext = os.path.basename(vid_path)
        filename, ext = os.path.splitext(filename_with_ext)
        v_name = filename

        falldown_detector = FalldownDetector(wbh=wbh, v_name=v_name, timestamp=timestamp, m_name=m_name)

        cap = cv2.VideoCapture(vid_path)
        fps = 30
        num_frame = 0
        if cap.get(cv2.CAP_PROP_FPS):
            fps = cap.get(cv2.CAP_PROP_FPS)
            w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        tracker = BoTSORT(bot_sort_args, fps)

        while cap.isOpened():
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, (1280, 720))    
                v_frame = frame.copy()
                current_datetime = datetime.now()
                detections = []
                skeletons = []
                temp_call_args = copy.deepcopy(call_args)
                temp_call_args['inputs'] = frame         

                for _ in inferencer(**temp_call_args):
                    pred = _['predictions'][0]
                    # logger.info(f'frame #{num_frame} pose_results- {l_p} person detect!')
                    pred.sort(key = lambda x: x['bbox'][0][0])

                    for p in pred:
                        keypoints = p['keypoints']
                        keypoints_scores = p['keypoint_scores']
                        detection = [*p['bbox'][0], p['bbox_score']]        
                        detections.append(detection)
                        skeletons.append([a + [b] for a, b in zip(keypoints, keypoints_scores)])
                detections = np.array(detections, dtype=np.float32)
                skeletons = np.array(skeletons, dtype=np.float32)
                tracks = tracker.update(detections, skeletons, frame)

                meta_data = {
                            'source': vid_path,
                            'current_datetime': current_datetime,
                            'timestamp': timestamp,
                            'fps': int(fps),
                            'num_frame':num_frame,                       
                            'frame_size': (int(w), int(h))} 

                if debug_args.visualize:
                    for i, track in enumerate(tracks):
                        skeletons = track.skeletons
                        detection = track.tlbr
                        tid = track.track_id
                        v_frame = draw_bbox_skeleton.draw(v_frame, tid, detection, skeletons[-1])
                    meta_data['v_frame'] = v_frame

                falldown_detector.update([tracks, meta_data])          
                num_frame += 1                
            else:
                break
        cap.release()

if __name__ == '__main__':
    main()