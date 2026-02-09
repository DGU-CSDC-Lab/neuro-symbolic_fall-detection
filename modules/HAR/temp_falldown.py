import time
import numpy as np
from collections import deque
from modules.HAR.module.Loader import TSSTG
from utils.logger import get_logger
from utils._visualize import Visualizer
from inputs.configs.variable import get_falldown_args, get_debug_args
from utils.WorkbookHandler import *





gt_path = '/inputs/Dataset/test-for-2025/GT.xlsx'
wbh = WorkbookHandler(gt_path=gt_path)
v_name = 'Falldown_44'

logger = get_logger(name="[CSDC]", console=True, file=False)


def preprocess(skeletons, frame_step):
    skeletons = deque(skeletons, maxlen=frame_step)
    for i, sk in enumerate(skeletons):
        if i == frame_step:
            break
        indices_14 = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]        
        skeletons[i] = sk[indices_14]

    return np.array(skeletons)

MAX_LEN = 40
N = 12
THRESHOLD = 0.75
MAX_NORMAL_COUNT = 800
event_deque = deque(maxlen=MAX_LEN)
def check_event(action_name='Normal', confidence=0, threshold=0.6):
    
    if action_name == 'Fall Down' and 0.85 < confidence:
        event_deque.append('Normal')
    elif action_name == 'Fall Down' and THRESHOLD < confidence:
        event_deque.append('Fall Down')
    else:
        event_deque.append('Normal')

    fall_conter = 0
    for evt in event_deque:
        if evt == "Fall Down":
            fall_conter += 1
    if N <= fall_conter:
        event_deque.clear()
        return True
    return False   


is_longterm_check = False
MAX_PERSON = 10
FPS = 30
hold_frames = [[] for x in range(MAX_PERSON)]
count = [0 for x in range(MAX_PERSON)]
LONGTERM_THRESHOLD = 1500.0
HOLD_TIME = 10

def check_longterm(tracks, meta_data):
    event = ['normal', 1.0]
    tids = []
    global is_longterm_check

    for track in tracks:
        tid = track.track_id
        tids.append(tid)
        skeleton = track.skeletons[0]
        hold_frames[tid % MAX_PERSON].append(skeleton)
        if len(hold_frames[tid % MAX_PERSON]) > FPS * HOLD_TIME:
            hold_frames[tid % MAX_PERSON].pop(0)
    for i in range(MAX_PERSON):
        if i not in tids:
            hold_frames[i] = []
            count[i] = 0
    for i, hold in enumerate(hold_frames):
        if len(hold) >= FPS * HOLD_TIME:
            cur = None
            similarity = 0
            for skeletons in hold:
                if cur is None:
                    cur = skeletons
                else:
                    simil = np.linalg.norm(cur - skeletons)
                    similarity += simil
            confidence = similarity/(FPS * HOLD_TIME)
            if confidence < LONGTERM_THRESHOLD:
                count[i] += 1
                event[0] = 'normal'
                event[1] = str(count)
            else:
                count[i] = 0
                event[0] = 'longterm(counting)'
                event[1] = str(count)
    for i, c in enumerate(count):
        if c > HOLD_TIME * FPS:
            event[0] = 'longterm(detect)'
            count[i] = 0
            is_longterm_check = False #롱텀 체크 종료 조건이 롱텀 발생밖에 없음. TODO 버그
            return True
    return False


init_flag = False
args = get_falldown_args()
debug_args = get_debug_args()
action_model = TSSTG()
normal_count = 0
visualizer = Visualizer("falldown") 

y_pred = [] 
TP, TN, FP, FN = 0, 0, 0, 0

def Falldown(data):
    global init_flag
    global is_longterm_check #나쁜구조 TODO
    global normal_count
    global TP, TN, FP, FN

    if data:
        if data == "end_flag":
            logger.warning("Falldown process end.")
            if debug_args.visualize:    
                visualizer.merge_img_to_video()

            # 영상 끝나면 저장 워크북
            #FPR(False Positive Rate) = FP / (FP + TN)
            fpr_fixed_threshold = FP / (FP + TN) if (FP + TN) > 0 else 0.0
            accuracy = (TP + TN) / (TP + TN + FP + FN)
            recall    = TP / (TP + FN) if (TP + FN) != 0 else 0
            precision = TP / (TP + FP) if (TP + FP) != 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0
            beta = 0.5
            f0_5 = (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall) \
            if (beta**2 * precision + recall) != 0 else 0

            wbh.record_video_result([v_name, TP, TN, FP, FN, accuracy, recall, precision, f1, f0_5, fpr_fixed_threshold])

            from pathlib import Path
            wbh.save("_____REEET.xlsx")
            return
            
        tracks, meta_data = data

        if init_flag == False:
            if debug_args.visualize:
                visualizer.mkdir(meta_data['timestamp'])
            init_flag = True

    ## 루틴 시작 ##
        action_name = 'Normal'
        confidence = 0      


        for i, track in enumerate(tracks):
            skeletons = track.skeletons
            if len(skeletons) < args.frame_step:
                continue

            tid = track.track_id
            skeletons = preprocess(skeletons=skeletons, frame_step=args.frame_step)

            out = action_model.predict(skeletons, meta_data['frame_size'])
            action_name = action_model.class_names[out[0].argmax()]
            confidence = out[0][1]

            if action_name == "Fall Down":
                break
        
        # TODO 영상에서 낙상이 있으면 작동되게 구현되어 있음. 롱텀 제대로 구현하려면 낙상 이벤트가 id별로 관리되야함.
        ##### 모델이 예측한 데이터 기록 !공통
        FALLDOWN_LABEL = 1
        NORMAL_LABEL = 0
        if action_name == 'pending..':
            l_ret = -1
        elif action_name == "Fall Down":
            l_ret = FALLDOWN_LABEL
            y_pred.append(l_ret)
        elif action_name == "Lying Down":
            l_ret = 2
            y_pred.append(l_ret)
        else:
            l_ret = 0
            y_pred.append(l_ret)

        f = meta_data["num_frame"] + 1
        
        # 결과 저장 #!임시 !TEMP !
        gt_df = wbh.get_gt_df()
        row_df = gt_df[(gt_df['Video'] == v_name+".mp4") & (gt_df['Frame'] == f)]
        gt = row_df.iloc[0]['GroundTruth']
        
        #실제로 낙상이고, 낙상으로 예측
        _TP = 1 if (gt == FALLDOWN_LABEL and l_ret == FALLDOWN_LABEL) else 0
        TP += _TP
        #실제로 일반이고, 일반으로 예측
        _TN = 1 if (gt == NORMAL_LABEL and l_ret == NORMAL_LABEL) else 0
        TN += _TN
        #실제로 일반이고, 낙상으로 예측
        _FP = 1 if (gt == NORMAL_LABEL and l_ret == FALLDOWN_LABEL) else 0
        FP += _FP
        #실제로 낙상이고, 일반으로 예측
        _FN = 1 if (gt == FALLDOWN_LABEL and l_ret == NORMAL_LABEL) else 0
        FN += _FN    

        frame_ret = [l_ret, v_name, f, gt, _TP, _TN, _FP, _FN]
        wbh.record_frame_result(frame_ret)

#################### TODO 임시 
        # if check_event(action_name=action_name, confidence=confidence, threshold=args.threshhold):
        #     logger.info(f"action: falldown, {confidence}  {meta_data['num_frame']}")
        #     is_longterm_check = True
        #     normal_count = 0
        # else:
        #     action_name = 'Normal' #TODO 임시. 그려지는 루틴이 분리가 안되서 임시 처리
        #     if MAX_NORMAL_COUNT <= normal_count:
        #         is_longterm_check = False
        #     normal_count += 1
            
        # if is_longterm_check:
        #     if check_longterm(tracks=tracks, meta_data=meta_data):
        #         logger.info(f"action: longterm, {meta_data['num_frame']}")
        #         action_name = "longterm"
#####################

        if debug_args.visualize:
            if action_name == "Fall Down":
                visualizer.save_temp_image([meta_data["v_frame"], action_name, confidence], meta_data["num_frame"], color="red")
            else:
                visualizer.save_temp_image([meta_data["v_frame"], action_name, confidence], meta_data["num_frame"])
    else:
        time.sleep(0.0001)
