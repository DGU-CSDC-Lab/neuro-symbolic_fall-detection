from openpyxl import load_workbook
import pandas as pd 

# gt_workbook_utils.py
import openpyxl
import pandas as pd

class WorkbookHandler:
    """
    Ground Truth 엑셀/워크북 및 기록 로직을 캡슐화하는 클래스 예시.
    """
    def __init__(self, gt_path=None, model_name="None"):
        """
        :param gt_path: GT(Ground Truth) 정보가 담긴 엑셀 파일 경로
        :param model_name: 모델 이름 (엑셀 시트 헤더 표기에 사용)
        """
        self.gt_path = gt_path
        self.model_name = model_name
        
        # 내부에서 사용할 변수들 초기화
        self.workbook = None
        self.frame_sheet = None
        self.video_sheet = None
        self.gt_df = None  # Ground Truth 정보를 pandas DataFrame 으로 보관
        
        # 초기화 루틴 실행
        self._init_workbook()

    def _init_workbook(self):
        """
        워크북, 시트, GT용 DataFrame을 초기화하는 내부 메서드
        """
        if self.gt_path is None:
            print("[GTWorkbookHandler] gt_path가 None입니다. Workbook을 생성하지 않습니다.")
            return

        # 1) GT 엑셀을 읽어 pandas DataFrame 으로 보관
        self.gt_df = pd.read_excel(self.gt_path)

        # 2) 엑셀 Workbook 생성 (openpyxl)
        self.workbook = openpyxl.Workbook()

        # 3) frame_sheet (기본 sheet)
        self.frame_sheet = self.workbook.active
        self.frame_sheet.title = "frame"
        frame_headers = [
            f"{self.model_name}_prediction",  # 예측한 라벨
            "src_video",                      # 어떤 비디오 파일에서 추론?
            "src_frame",                      # 해당 비디오의 프레임 번호
            "gt",                             # 실제 정답(Ground Truth)
            "TP", "TN", "FP", "FN",            # 통계값 기록용
            "3d_y",                           # 
            "confi",                          # 
        ]
        self.frame_sheet.append(frame_headers)

        # 4) video_sheet (비디오별 통계 기록용)
        self.video_sheet = self.workbook.create_sheet("video")
        video_headers = [
            "src_video",
            "TP", "TN", "FP", "FN",
            "accuracy", "recall", "precision",
            "f1score", "f0.5score", "FPR"
        ]
        self.video_sheet.append(video_headers)

        print("[GTWorkbookHandler] Workbook, 시트 및 GT DataFrame이 초기화되었습니다.")

    def record_frame_result(self, frame_result):
        """
        프레임별 결과를 frame_sheet에 추가.
        frame_result 예시: [pred_label, v_name, frame_idx, gt_label, TP, TN, FP, FN]

        :param frame_result: list or tuple 형태
        """
        if self.frame_sheet is not None:
            self.frame_sheet.append(frame_result)
        else:
            print("[GTWorkbookHandler] frame_sheet이 존재하지 않습니다. 기록 실패!")

    def record_video_result(self, video_result):
        """
        비디오별 결과(통계치)를 video_sheet에 추가.
        video_result 예시: [v_name, TP, TN, FP, FN, accuracy, recall, precision, f1, f0_5, FPR]

        :param video_result: list or tuple 형태
        """
        if self.video_sheet is not None:
            self.video_sheet.append(video_result)
        else:
            print("[GTWorkbookHandler] video_sheet가 존재하지 않습니다. 기록 실패!")

    def save(self, save_path):
        """
        만들어진 워크북을 지정한 경로에 저장.
        """
        if self.workbook is not None:
            self.workbook.save(save_path)
            print(f"[GTWorkbookHandler] Workbook has been saved to: {save_path}")
        else:
            print("[GTWorkbookHandler] workbook이 None입니다. 저장 실패!")

    def get_gt_df(self):
        """
        외부에서 GT용 DataFrame을 직접 활용할 수 있도록 리턴
        :return: pd.DataFrame
        """
        return self.gt_df



# def init_GT_workbook_and_sheet(gt_path=None, m_name="None"):
#     import openpyxl

#     if gt_path == None:
#         return None, None

#     gt_df = pd.read_excel(gt_path)

#     # 'Video', 'Frame', 'GT_cls2', 'GT_cls3' 원래 있던 데이터
#     frame_headers = [m_name+'_prediction', 'src_video', 'src_frame', 'gt', 'TP', 'TN', 'FP', 'FN']
#     workbook = openpyxl.Workbook()
#     frame_sheet = workbook.active
#     frame_sheet.title = "frame"
#     frame_sheet.append(frame_headers)
    
#     video_sheet = workbook.create_sheet("video")
#     video_headers = ['src_video', 'TP', 'TN', 'FP', 'FN', 'accuracy', 'recall', 'precision', 'f1score', 'f0.5score', 'FPR']  
#     video_sheet.append(video_headers)

#     return workbook, frame_sheet, video_sheet, gt_df



# workbook, frame_sheet, video_sheet, gt_df = init_GT_workbook_and_sheet(gt_path=gt_path, m_name=m_name)
