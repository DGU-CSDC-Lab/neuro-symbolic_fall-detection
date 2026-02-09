import pandas as pd
import os

# 1. 원본 엑셀 경로 설정
input_path = "_RET_DEPTH__019.xlsx"   # 너의 원본 파일 이름으로 바꿔줘
output_path = "_RET_DEPTH__019_new.xlsx"  # 새로 저장할 파일 이름

# 2. 엑셀 읽기
df = pd.read_excel(input_path)

# 3. 각 비디오별로 1~13프레임을 채워 넣을 새 행 생성
new_rows = []
videos = df['src_video'].unique()

for v in videos:
    # 이미 존재하는 프레임 체크
    existing_frames = set(df[df['src_video'] == v]['src_frame'].tolist())
    
    for frame in range(1, 14):  # 1~13 프레임
        if frame not in existing_frames:
            new_rows.append({
                'depth_prediction': 0,  # 모델 예측 없음 → 0으로
                'src_video': v,
                'src_frame': frame,
                'gt': 0,               # 초기 1~13프레임은 비낙상으로 가정
                'TP': 0,
                'TN': 1,               # True Negative로 처리
                'FP': 0,
                'FN': 0
            })

# 4. 새 행들을 DataFrame으로 만들기
new_df_part = pd.DataFrame(new_rows)

# 5. 원본 df와 합치고, (src_video, src_frame) 기준으로 중복 제거 + 정렬
full_df = pd.concat([df, new_df_part], ignore_index=True)

full_df = (
    full_df
    .drop_duplicates(subset=['src_video', 'src_frame'])
    .sort_values(['src_video', 'src_frame'])
    .reset_index(drop=True)
)

# 6. 새로운 엑셀로 저장
full_df.to_excel(output_path, index=False)

print(f"✅ 저장 완료: {os.path.abspath(output_path)}")
