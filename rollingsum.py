import pandas as pd

# 파일 경로 설정
file_path = 'v2_test.txt'
output_path = 'with_C_prediction_filtered.txt'

# 데이터 불러오기
df = pd.read_csv(file_path, sep="\t")

# 기본 C_prediction 계산 (OR 연산)
df['C_prediction'] = df['stgcn_prediction'] | df['depth_prediction']

# 최근 80프레임 동안 depth_prediction에 1이 있었는지 여부 계산
rolling_sum = df['depth_prediction'].rolling(window=80, min_periods=40).sum()

# 조건: rolling_sum이 0이면서 NaN이 아닌 경우에만 덮어쓰기
mask = (rolling_sum == 0) & (rolling_sum.notna())
df.loc[mask, 'C_prediction'] = 0

# 결과 저장
df.to_csv(output_path, sep="\t", index=False)

print("파일 저장 완료:", output_path)
