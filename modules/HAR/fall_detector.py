import time
import numpy as np
from collections import deque
from modules.HAR.models.Loader import TSSTG
from utils.logger import get_logger
from utils._visualize import Visualizer
from inputs.configs.variable import get_falldown_args, get_debug_args
from utils.WorkbookHandler import *
FALLDOWN_LABEL = 1
NORMAL_LABEL = 0
import numpy as np

import numpy as np
from scipy.signal import savgol_filter

def detect_falls(
    positions_3d,
    fps=30,
    velocity_threshold=-0.3,
    accel_threshold=0.0,
    window_size=13,
    polyorder=2
):
    """
    최근 N프레임의 y좌표(1D)만 주어졌다고 가정하고,
    x=z=0으로 두어 3D 좌표(N,3)를 구성.
    Savitzky-Golay 필터(window_size=5, polyorder=2)로 속도·가속도 추정 후,
    마지막 프레임(=현재 프레임)의 낙상 여부를 판별한다.

    Parameters
    ----------
    y_values : list or np.ndarray of float
        길이 N인 y좌표 시계열 (마지막 원소가 '현재 프레임')

    fps : float
        초당 프레임 수 (기본 30)

    velocity_threshold : float
        y축 속도가 이 값보다 작으면(음수 방향으로 크게), 낙상이라 의심

    accel_threshold : float
        가속도 벡터 크기가 이 값보다 크면, 충격이 큰 낙상이라 의심

    window_size : int
        Savitzky-Golay 윈도우 크기 (홀수)

    polyorder : int
        Savitzky-Golay 다항식 차수 (window_size보다 작거나 같아야 함)

    Returns
    -------
    is_fall : bool
        마지막 프레임에서 낙상 여부

    vy_last : float
        마지막 프레임(현재)의 y축 속도 추정값

    acc_mag_last : float
        마지막 프레임(현재)의 가속도 벡터 크기
    """

    # 1) numpy array 변환
    positions_3d = np.asarray(positions_3d, dtype=float)
    N = len(positions_3d)
    if N < window_size:
        # 데이터가 window_size 미만이면 S-G 필터가 제대로 안 됨
        return False, None, None

    # 2) Savitzky–Golay 필터로 속도(deriv=1), 가속도(deriv=2) 계산
    dt = 1.0 / fps

    velocity_3d = np.zeros_like(positions_3d)
    acceleration_3d = np.zeros_like(positions_3d)

    for dim in range(3):
        velocity_3d[:, dim] = savgol_filter(
            positions_3d[:, dim],
            window_length=window_size,
            polyorder=polyorder,
            deriv=1,
            delta=dt
        )
        acceleration_3d[:, dim] = savgol_filter(
            positions_3d[:, dim],
            window_length=window_size,
            polyorder=polyorder,
            deriv=2,
            delta=dt
        )

    # 3) 마지막 프레임(현재 프레임)의 속도/가속도
    vel_last = velocity_3d[-1]          # [vx, vy, vz]
    acc_last = acceleration_3d[-1]      # [ax, ay, az]
    vy_last = vel_last[1]
    acc_mag_last = np.linalg.norm(acc_last)

    # 4) 낙상 여부 (단순 임계값 판정)
    is_fall = (vy_last < velocity_threshold) and (acc_mag_last > accel_threshold)

    return is_fall, vy_last, acc_mag_last



class FalldownDetector:
    def __init__(self, v_name, timestamp, wbh=None, m_name="stgcn"):
        args = get_falldown_args()
        debug_args = get_debug_args()

        self.logger    = get_logger("[Falldown]", console=True)
        self.wbh       = wbh
        ## TODO: 데이터와 모델은 등록해서 사용하는 형태로
        self.m_name = m_name
        self.model     = TSSTG()
        ##
        self.visualizer= Visualizer(v_name) if debug_args.visualize else None
        self.v_name    = v_name
        self.frame_step      = args.frame_step

        self.MAX_LEN = 40
        self.N = 12
        self.THRESHOLD = 0.75
        self.MAX_NORMAL_COUNT = 800
        self.event_deque = deque(maxlen=self.MAX_LEN)

        self.TP = 0
        self.TN = 0
        self.FP = 0
        self.FN = 0

        if self.visualizer != None:
            self.visualizer.mkdir(timestamp)

        if self.m_name == 'depth':
            import os
            import gzip
            import pickle
            def load_depth_pkl(pkl_path):
                with gzip.open(pkl_path, 'rb') as f:
                    return pickle.load(f)
            depth_pkl_path = os.path.join(args.depth_pkl_dir, v_name + '_depth.pkl.gz')
            self.depth_maps = load_depth_pkl(depth_pkl_path)

            for i in range(len(self.depth_maps)):
                depth_map = self.depth_maps[i]
                depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
                depth_norm = 1.0 - depth_norm
                self.depth_maps[i] = depth_norm

    def __del__(self):
        self.logger.warning("Falldown process end.")
        if self.visualizer != None:    
            self.visualizer.merge_img_to_video()

        #workbook
        fpr_fixed_threshold = self.FP / (self.FP + self.TN) if (self.FP + self.TN) > 0 else 0.0
        accuracy             = (self.TP + self.TN) / (self.TP + self.TN + self.FP + self.FN)
        recall               = self.TP / (self.TP + self.FN) if (self.TP + self.FN) != 0 else 0
        precision            = self.TP / (self.TP + self.FP) if (self.TP + self.FP) != 0 else 0
        f1                   = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0
        beta                 = 0.5
        f0_5                 = (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall) \
                            if (beta**2 * precision + recall) != 0 else 0
        self.wbh.record_video_result([
            self.v_name,
            self.TP,
            self.TN,
            self.FP,
            self.FN,
            accuracy,
            recall,
            precision,
            f1,
            f0_5,
            fpr_fixed_threshold
        ])
        self.wbh.save("_" + self.m_name + "____REEET.xlsx")
        return

    def preprocess(self,skeletons, frame_step):
        skeletons = deque(skeletons, maxlen=frame_step)
        for i, sk in enumerate(skeletons):
            if i == frame_step:
                break
            indices_14 = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]        
            skeletons[i] = sk[indices_14]
        return np.array(skeletons)

    def check_event(self, action_name='Normal', confidence=0, threshold=0.6):        
        if action_name == 'Fall Down' and 0.85 < confidence:
            self.event_deque.append('Normal')
        elif action_name == 'Fall Down' and self.THRESHOLD < confidence:
            self.event_deque.append('Fall Down')
        else:
            self.event_deque.append('Normal')

        fall_conter = 0
        for evt in self.event_deque:
            if evt == "Fall Down":
                fall_conter += 1
        if self.N <= fall_conter:
            self.event_deque.clear()
            return True
        return False   

    def update(self, data):
        if data:               
            tracks, meta_data = data
            action_name = 'Normal'

            tid_y_3d = 0 ### TEMP
            vel_y = 0

            confidence = 0
            min_y_3d = 0 #프레임 별로 가장 낮은 y 3d 
            num_frame = meta_data['num_frame']
            min_y_tid = -1
            for i, track in enumerate(tracks):
                skeletons = track.skeletons
                
                if len(skeletons) < self.frame_step:
                    continue

                tid = track.track_id
                skeletons = self.preprocess(skeletons=skeletons, frame_step=self.frame_step)
            ##############
                if self.m_name == 'depth': #TODO 임시구조
                    def convert2dposto3d(depth_norm, point2d: tuple[float, float]):
                        #미리 계산해 놓은 matrix
                        W = np.array(
                        [[ 4.86951065e-03, -1.58097866e-05, -1.03171512e-04],
                        [-1.02322349e-03, -8.85339861e-04, -3.56839050e-03],
                        [-3.22794723e+00, -2.63041147e+00,  5.08669456e+00]])
                        ##
                        x, y = point2d
                        pos_depth = depth_norm[y, x]
                        pos_depth = np.array([x, y, pos_depth])
                        pos3d = pos_depth @ W
                        return pos3d, depth_norm[y, x]

                    skt0 = skeletons[0]
                    # pos0_x, pos0_y = int(skt0[0][0]), int(skt0[0][1]) #[0]이 머리위치
                    pos_neck0 = (skt0[1]+skt0[2])/2.0
                    pos0_x, pos0_y = int(pos_neck0[0]), int(pos_neck0[1])
                    pos0_3d, pos0_depth = convert2dposto3d(depth_norm=self.depth_maps[num_frame-13], point2d=(pos0_x, pos0_y))

                    pos3d_list = []
                    for j, skt in enumerate(skeletons):
                        # pos_x, pos_y = int(skt[0][0]), int(skt[0][1]) #[0]이 머리위치                    
                        pos_neck = (skt[1]+skt[2])/2.0
                        pos_x, pos_y = int(pos_neck[0]), int(pos_neck[1])               
                        pos_3d, pos_depth = convert2dposto3d(depth_norm=self.depth_maps[num_frame-13+j], point2d=(pos_x, pos_y))

                        pos3d_list.append([0, pos_3d[1], 0])

                        ##
                        import math
                        import cv2 
                        # pos_depth = min((pos_depth-0.5)*1.3, 1.0)           
                        # color_scale = 1000.0
                        # pos_depth = (color_scale-(pos_depth*color_scale))/color_scale
                        pos_depth = (pos_depth-0.5) * 2
                        pos_depth = 1.0-pos_depth
                        d_color = int(pos_depth*255)
                        cv2.circle(meta_data["v_frame"], (pos_x, pos_y), 10, (d_color, d_color, d_color), -1)
                        ##

                    # 가장 최근 프레임 기준으로 3D 계산
                    skt13 = skeletons[13] # self.depth_maps[num_frame] -> 현재프레임 정보
                    pos_neck13 = (skt13[1]+skt13[2])/2.0
                    pos13_x, pos13_y = int(pos_neck13[0]), int(pos_neck13[1])
                    pos13_3d, pose13_depth = convert2dposto3d(depth_norm=self.depth_maps[num_frame], point2d=(pos13_x, pos13_y))
                    min_y_3d = min(pos13_3d[1], min_y_3d) #스켈레톤 중 타겟 좌표
            ##############

                ######################
                acc = 0
                if self.m_name == 'stgcn':            
                    out = self.model.predict(skeletons, meta_data['frame_size'])
                    action_name = self.model.class_names[out[0].argmax()]
                    confidence = out[0][1]
                    if action_name == "Fall Down":
                        break

                else: # falldown with depth
                    def check_point_floor_collision(point:tuple[float, float, float], floor_height=-2.7, th=2.50):
                        if pos_3d[1] - floor_height < th:
                            return True
                        return False

                    is_fall, vel_y, acc = detect_falls(pos3d_list)
                    confidence = min(vel_y, confidence)

                    # 바닥에 있을 때 영상 표시
                    if check_point_floor_collision(point=pos13_3d):                    
                        cv2.circle(meta_data["v_frame"], (pos13_x, pos13_y), 5, (255, 0, 0), -1)
                        if is_fall:
                            print("frame", num_frame+1, 'tid:', tid, "pos2d:", pos_neck13,"pose3d:", pos13_3d, vel_y, acc)
                            tid_y_3d = pos13_3d[1]                                               
                            min_y_tid = tid
                            action_name = "Fall Down"
            
            # TODO 영상에서 낙상이 있으면 작동되게 구현되어 있음. 롱텀 제대로 구현하려면 낙상 이벤트가 id별로 관리되야함.

            if action_name == 'pending..':
                l_ret = -1
            elif action_name == "Fall Down":
                l_ret = FALLDOWN_LABEL
            elif action_name == "Lying Down":
                l_ret = 2
            else:
                l_ret = 0
           
            gt_df = self.wbh.get_gt_df()
            row_df = gt_df[(gt_df['Video'] == self.v_name+".mp4") & (gt_df['Frame'] == meta_data["num_frame"]+1)]
            gt = row_df.iloc[0]['GroundTruth']
            
            #실제로 낙상이고, 낙상으로 예측
            _TP = 1 if (gt == FALLDOWN_LABEL and l_ret == FALLDOWN_LABEL) else 0
            self.TP += _TP
            #실제로 일반이고, 일반으로 예측
            _TN = 1 if (gt == NORMAL_LABEL and l_ret == NORMAL_LABEL) else 0
            self.TN += _TN
            #실제로 일반이고, 낙상으로 예측
            _FP = 1 if (gt == NORMAL_LABEL and l_ret == FALLDOWN_LABEL) else 0
            self.FP += _FP
            #실제로 낙상이고, 일반으로 예측
            _FN = 1 if (gt == FALLDOWN_LABEL and l_ret == NORMAL_LABEL) else 0
            self.FN += _FN    

            frame_ret = [l_ret, self.v_name, meta_data["num_frame"]+1, gt, _TP, _TN, _FP, _FN, min_y_3d, confidence, min_y_tid, tid_y_3d]
            self.wbh.record_frame_result(frame_ret)

            if self.visualizer != None:               
                if action_name == "Fall Down":
                    self.visualizer.save_temp_image([meta_data["v_frame"], action_name, confidence], meta_data["num_frame"], color="red")
                else:
                    self.visualizer.save_temp_image([meta_data["v_frame"], action_name, confidence], meta_data["num_frame"])