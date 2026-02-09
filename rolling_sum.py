import os
import glob
import numpy as np
import pandas as pd

# 경로/파라미터 설정
STGCN_FILE   = "output/stgcn/_stgcn____REEET.xlsx"       # ST-GCN 결과 파일
DEPTH_PATTERN = "output/depth/_depth____REEET_*.xlsx"    # depth 결과 파일 패턴
RESULT_DIR    = "output/result"                          # 최종 결과 xlsx / summary txt 저장 폴더
SUMMARY_TXT   = os.path.join(RESULT_DIR, "summary.txt")  # 요약 txt

WINDOW = 80        # rolling window 크기
MIN_PERIODS = 40   # 최소 프레임 수


def find_col(cols, candidates):
    """
    컬럼 이름 리스트(cols)에서 candidates에 해당하는 이름(또는 substring)을 찾아 반환.
    예: candidates=['prediction'] 이면 'prediction', 'Prediction', 'predictions' 등도 잡도록.
    """
    cols_lower = [c.lower() for c in cols]

    # 1) 완전 일치 우선
    for cand in candidates:
        cand_lower = cand.lower()
        for c, cl in zip(cols, cols_lower):
            if cl == cand_lower:
                return c

    # 2) 부분 일치
    for cand in candidates:
        cand_lower = cand.lower()
        for c, cl in zip(cols, cols_lower):
            if cand_lower in cl:
                return c

    raise KeyError(f"Cannot find any of {candidates} in columns: {list(cols)}")


def compute_metrics(gt, pred):
    """gt, pred(0/1)로부터 TP/TN/FP/FN 및 각종 지표 계산"""
    gt   = np.asarray(gt, dtype=int)
    pred = np.asarray(pred, dtype=int)

    TP = int(np.sum((gt == 1) & (pred == 1)))
    TN = int(np.sum((gt == 0) & (pred == 0)))
    FP = int(np.sum((gt == 0) & (pred == 1)))
    FN = int(np.sum((gt == 1) & (pred == 0)))

    total = TP + TN + FP + FN

    accuracy  = (TP + TN) / total if total > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return TP, TN, FP, FN, accuracy, precision, recall, f1


def make_C_and_result_for_one_depth(stgcn_frame: pd.DataFrame, depth_file: str, summary_f):
    # 1) depth 파일 읽기
    depth_df = pd.read_excel(depth_file, sheet_name=0)

    # 컬럼명 공백 제거
    stgcn = stgcn_frame.copy()
    stgcn.columns = [c.strip() for c in stgcn.columns]
    depth_df.columns = [c.strip() for c in depth_df.columns]

    # 2) 컬럼 이름 찾기
    stgcn_video_col = find_col(stgcn.columns, ["video", "src_video"])
    stgcn_frame_col = find_col(stgcn.columns, ["frame", "src_frame"])
    stgcn_pred_col  = find_col(stgcn.columns, ["prediction"])
    stgcn_gt_col    = find_col(stgcn.columns, ["gt", "groundtruth"])

    depth_video_col = find_col(depth_df.columns, ["video", "src_video"])
    depth_frame_col = find_col(depth_df.columns, ["frame", "src_frame"])
    depth_pred_col  = find_col(depth_df.columns, ["prediction"])

    # 3) 필요한 열만 추출 후 표준 이름으로 변경
    stgcn_sub = stgcn[[stgcn_video_col, stgcn_frame_col, stgcn_pred_col, stgcn_gt_col]].copy()
    stgcn_sub.rename(
        columns={
            stgcn_video_col: "src_video",
            stgcn_frame_col: "src_frame",
            stgcn_pred_col:  "stgcn_prediction",
            stgcn_gt_col:    "gt",
        },
        inplace=True,
    )

    depth_sub = depth_df[[depth_video_col, depth_frame_col, depth_pred_col]].copy()
    depth_sub.rename(
        columns={
            depth_video_col: "src_video",
            depth_frame_col: "src_frame",
            depth_pred_col:  "depth_prediction",
        },
        inplace=True,
    )

    # 4) (src_video, src_frame) 기준으로 inner join
    merged = pd.merge(
        stgcn_sub,
        depth_sub,
        on=["src_video", "src_frame"],
        how="inner",
        validate="one_to_one",
    )

    if merged.empty:
        print(f"[WARN] merged result is empty for depth file: {depth_file}")
        return

    # 타입 정리
    for col in ["stgcn_prediction", "depth_prediction", "gt"]:
        merged[col] = merged[col].astype(int)

    # 비디오, 프레임 순으로 정렬
    merged = merged.sort_values(by=["src_video", "src_frame"]).reset_index(drop=True)

    # 5) 비디오별로 OR + rolling(depth 기준) 적용
    def apply_or_and_rolling(group: pd.DataFrame) -> pd.DataFrame:
        # 기본 OR
        c_or = (group["stgcn_prediction"] | group["depth_prediction"]).astype(int)

        # depth_prediction 기준 rolling 합
        depth_series = group["depth_prediction"]
        rolling_sum = depth_series.rolling(window=WINDOW, min_periods=MIN_PERIODS).sum()

        # 최근 WINDOW 프레임 동안 depth_prediction == 1이 한 번도 없었던 구간
        mask = (rolling_sum == 0) & (rolling_sum.notna())

        # C_prediction 초기값은 OR 결과
        c_final = c_or.copy()
        # 조건 만족 구간만 0으로 덮어쓰기
        c_final[mask] = 0

        group["C_prediction"] = c_final
        group["result"] = c_final  # 최종 예측

        return group

    merged = merged.groupby("src_video", group_keys=False).apply(apply_or_and_rolling)

    # 6) 메트릭 계산
    TP, TN, FP, FN, acc, prec, rec, f1 = compute_metrics(
        merged["gt"], merged["result"]
    )

    # 7) 엑셀 저장 (frames + metrics)
    os.makedirs(RESULT_DIR, exist_ok=True)
    depth_base = os.path.splitext(os.path.basename(depth_file))[0]
    out_xlsx = os.path.join(RESULT_DIR, depth_base + "_C_prediction.xlsx")

    metrics_df = pd.DataFrame(
        [
            {
                "depth_file": depth_base,
                "TP": TP,
                "TN": TN,
                "FP": FP,
                "FN": FN,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }
        ]
    )

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        merged.to_excel(writer, index=False, sheet_name="frames")
        metrics_df.to_excel(writer, index=False, sheet_name="metrics")

    # 8) summary.txt 한 줄 추가
    summary_f.write(
        f"{depth_base}\t{TP}\t{TN}\t{FP}\t{FN}\t"
        f"{acc:.6f}\t{prec:.6f}\t{rec:.6f}\t{f1:.6f}\n"
    )


def main():
    # ST-GCN 파일 체크
    if not os.path.exists(STGCN_FILE):
        print(f"[ERROR] ST-GCN 파일을 찾을 수 없습니다: {STGCN_FILE}")
        return

    # depth 파일들 찾기
    depth_files = sorted(glob.glob(DEPTH_PATTERN))
    if not depth_files:
        print(f"[ERROR] depth 파일이 없습니다. 패턴: {DEPTH_PATTERN}")
        return

    print(f"[INFO] ST-GCN 파일: {STGCN_FILE}")
    print(f"[INFO] depth 파일 개수: {len(depth_files)}")

    # ST-GCN frame 시트 로드
    stgcn_frame = pd.read_excel(STGCN_FILE, sheet_name=0)

    # 결과 폴더 및 summary 초기화
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(SUMMARY_TXT, "w", encoding="utf-8") as f:
        f.write("depth_file\tTP\tTN\tFP\tFN\taccuracy\tprecision\trecall\tf1\n")

        for depth_file in depth_files:
            make_C_and_result_for_one_depth(stgcn_frame, depth_file, f)

    print(f"[INFO] summary 저장 완료: {SUMMARY_TXT}")


if __name__ == "__main__":
    main()
