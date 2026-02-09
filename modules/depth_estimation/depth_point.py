import cv2
import torch
import numpy as np
import matplotlib
from Models.Depth_Anything.depth_anything_v2.dpt import DepthAnythingV2

# 설정
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
HD_SIZE = (1280, 720)

# 모델 로드
model_configs = {
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
}
encoder = 'vitl'
model = DepthAnythingV2(**model_configs[encoder])
model.load_state_dict(torch.load('/home/workspace/Models/Depth_Anything/checkpoints/depth_anything_v2_vitl.pth'))
model = model.to(DEVICE).eval()

# 이미지 불러오기
test_img = cv2.imread('output_frame/frame_00001.png')
resized_img = cv2.resize(test_img, HD_SIZE)

# 추정된 depth 계산
depth = model.infer_image(resized_img)

print(f"Depth Value Range: min={depth.min():.4f}, max={depth.max():.4f}")

# 최솟값과 최댓값
depth_min = depth.min()
depth_max = depth.max()

# 인덱스 찾기
min_index = np.unravel_index(np.argmin(depth), depth.shape)  # (y, x)
max_index = np.unravel_index(np.argmax(depth), depth.shape)

print(f"Depth Min Value: {depth_min:.4f} at {min_index} (y, x)")
print(f"Depth Max Value: {depth_max:.4f} at {max_index} (y, x)")


# 여러 타겟 좌표 설정 (x, y)
target_points = [
    (int(2030/3), int(430/3)), # 제일 멀리 떨어져 있는 바닥 좌표
    (int(585/3), int(1315/3)), # 왼쪽 바닥 좌표
    (int(3450/3), int(1235/3)), # 오른쪽 바닥 좌표
    # (482, 68), # 가장 멀리 떨어져 있는 좌표 depth_min
    # (0, 661), # 가장 가까이 있는 좌표 depth_max
    # (int(1280/2), 719), # 바닥에서 카메라와 가장 가까운 좌표
    # (int(1149/3), int(2157/3)), # 바닥에서 카메라와 가장 가까운 좌표의 왼쪽의 벽과 경계면의 좌표
    # (int(2907/3), int(2157/3)), # 바닥에서 카메라와 가장 가까운 좌표의 오른쪽의 벽과 경계면의 좌표
    # (int(855/3), int(1760/3)), # 왼쪽 벽과의 경계면의 가운데 좌표
    # (int(3198/3), int(1722/3)), # 오른쪽 벽과의 경계면의 가운데 좌표
    (int((676+195)/2), int((438+143)/2)), # 바닥의 왼쪽 가운데 좌표
    (int((1150+676)/2), int((411+143)/2)), # 바닥의 오른쪽 가운데 좌표
    (int((435+913)/2), int((290+277)/2)), # 바닥의 위의 삼각형의 가운데 점
    (int((585/3+3450/3)/2), int((1315/3+1235/3)/2)), # 바닥의 중심점(매트 포함)
    (int(((676+195)/2+2030/3)/2), int(((438+143)/2+430/3)/2)), # 왼쪽 가운데의 윗쪽 가운데 좌표
    (int((585/3+(676+195)/2)/2), int((1315/3+(438+143)/2)/2)), # 왼쪽 가운데의 아래쪽 가운데 좌표
    (int(((1150+676)/2+2030/3)/2), int(((411+143)/2+430/3)/2)), # 오른쪽 가운데의 윗쪽 가운데 좌표
    (int(((1150+676)/2+3450/3)/2), int(((411+143)/2+1235/3)/2)), # 오른쪽 가운데의 아래쪽 가운데 좌표
    # (int(372/3), int(900/3)), # 왼쪽 벽과 붙어 있는 기둥 좌표
    # (int(1023/3), int(513/3)), # 문쪽 왼쪽 기둥 좌표
    # (int(1536/3), int(252/3)), # 문쪽 오른쪽 기둥 좌표표
    # (int(()/2), int(()/2)),
]

# 정규화된 depth 맵 계산
depth_norm_full = (depth - depth.min()) / (depth.max() - depth.min()) * 255
depth_norm_full = depth_norm_full.astype(np.uint8)

# 복사본 원본 이미지에 표시용
annotated_img = resized_img.copy()

# 타겟 좌표 표시 및 depth 정보 출력
for (x, y) in target_points:
    if 0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]:
        raw_depth = depth[y, x]
        norm_depth = depth_norm_full[y, x]

        # 터미널에 원시 depth 출력
        print(f"Pixel ({x}, {y}) - Raw Estimated Depth: {raw_depth:.4f} / Normalized: {norm_depth}")

        # 이미지에 텍스트 표시 (정규화된 값을 시각화용으로 사용)
        cv2.circle(annotated_img, (x, y), radius=5, color=(0, 0, 255), thickness=-1)
        cv2.putText(annotated_img, f"Pixel ({x}, {y})|{norm_depth}", (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    else:
        print(f"좌표 ({x}, {y})는 이미지 범위를 벗어났습니다.")

# 결과 저장
cv2.imwrite('depth_overlay_on_rgb_11.png', annotated_img)