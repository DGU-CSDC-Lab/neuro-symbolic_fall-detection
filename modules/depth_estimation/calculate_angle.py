## (3840, 2160)
# (2028, 429)
# 오른쪽 바닥 (3450, 1233)
# 왼쪽 바닥 (585,1314)

# 실내 구조
# h = 2.7m, x,y  = 3.3m, 3.3m

'''
Pixel (676, 143) - Raw Estimated Depth: 29.8471 / Normalized: 7  (0, -2.7, (2*(3.3*3.3))**0.5))
Pixel (195, 438) - Raw Estimated Depth: 115.0352 / Normalized: 30  (-((3.3*3.3)/2)**0.5, -2.7, (2*(3.3*3.3))**0.5)/2)
Pixel (1150, 411) - Raw Estimated Depth: 115.4562 / Normalized: 30  (((3.3*3.3)/2)**0.5, -2.7, (2*(3.3*3.3))**0.5)/2)
Pixel (482, 68) - Raw Estimated Depth: 2.0433 / Normalized: 0
Pixel (0, 661) - Raw Estimated Depth: 935.5480 / Normalized: 255
Pixel (640, 719) - Raw Estimated Depth: 199.7672 / Normalized: 54  
Pixel (383, 719) - Raw Estimated Depth: 196.6237 / Normalized: 53  
Pixel (969, 719) - Raw Estimated Depth: 195.9850 / Normalized: 52
Pixel (285, 586) - Raw Estimated Depth: 160.6582 / Normalized: 43
Pixel (1066, 574) - Raw Estimated Depth: 165.4004 / Normalized: 44
Pixel (435, 290) - Raw Estimated Depth: 71.1167 / Normalized: 18  (-((3.3**2 / 2)**0.5)/2, -2.7, 3 * ((2 * (3.3**2))**0.5) / 4)
Pixel (913, 277) - Raw Estimated Depth: 66.4571 / Normalized: 17  (((3.3**2 / 2)**0.5)/2, -2.7, 3 * ((2 * (3.3**2))**0.5) / 4)
Pixel (674, 283) - Raw Estimated Depth: 69.4900 / Normalized: 18  (0, -2.7, 3 * ((2 * (3.3**2))**0.5) / 4)
Pixel (672, 425) - Raw Estimated Depth: 122.0083 / Normalized: 32  (0, -2.7, (2*(3.3*3.3))**0.5)/2)
Pixel (556, 216) - Raw Estimated Depth: 49.0814 / Normalized: 12  (-((3.3**2 / 2)**0.5)/4, -2.7, 7 * ((2 * (3.3**2))**0.5) / 8)
Pixel (315, 364) - Raw Estimated Depth: 89.8119 / Normalized: 23  (-3 * ((3.3**2 / 2)**0.5)/4, -2.7, 5 * ((2 * (3.3**2))**0.5) / 8)
Pixel (794, 210) - Raw Estimated Depth: 47.8937 / Normalized: 12  (((3.3**2 / 2)**0.5)/4, -2.7, 7 * ((2 * (3.3**2))**0.5) / 8)
Pixel (1031, 344) - Raw Estimated Depth: 84.9186 / Normalized: 22  (3 * ((3.3**2 / 2)**0.5)/4, -2.7, 5 * ((2 * (3.3**2))**0.5) / 8)
Pixel (124, 300) - Raw Estimated Depth: 146.7996 / Normalized: 39  (-((3.3**2 / 2)**0.5)/4, -1.8, ((2 * (3.3**2))**0.5) / 2)
Pixel (341, 171) - Raw Estimated Depth: 106.1015 / Normalized: 28  (-(1.2**2 / 2)**0.5, -1.8, (((2 * (3.3**2))**0.5) / 2) + ((1.2**2 / 2)**0.5))
Pixel (512, 84) - Raw Estimated Depth: 73.3942 / Normalized: 19  (-(2.2**2 / 2)**0.5, -1.8, (((2 * (3.3**2))**0.5) / 2) + ((2.2**2 / 2)**0.5))
Pixel (695, 1185) - Depth:   (0, -2.7, 0) # 카메라 수직 아래 바닥의 픽셀 좌표, 뎁스값을 알 수 없음음
'''
# 두 직선의 교점을 구하는 코드
# import numpy as np

# def get_line_equation(p1, p2):
#     """
#     두 점 (p1, p2)으로부터 직선의 방정식을 반환 (ax + by = c 형태)
#     """
#     x1, y1 = p1
#     x2, y2 = p2

#     a = y2 - y1
#     b = x1 - x2
#     c = a * x1 + b * y1
#     return a, b, c

# def compute_intersection(p1, p2, p3, p4):
#     """
#     두 직선 (p1~p2, p3~p4)의 교점을 계산
#     """
#     a1, b1, c1 = get_line_equation(p1, p2)
#     a2, b2, c2 = get_line_equation(p3, p4)

#     determinant = a1 * b2 - a2 * b1

#     if determinant == 0:
#         return None  # 평행 or 동일 선분

#     x = (c1 * b2 - c2 * b1) / determinant
#     y = (a1 * c2 - a2 * c1) / determinant
#     return (x, y)

# p1 = (195, 438)
# p2 = (383, 719)

# p3 = (1150, 411)
# p4 = (969, 719)

# intersection = compute_intersection(p1, p2, p3, p4)

# if intersection:
#     print(f"교점 좌표: {intersection}")
# else:
#     print("두 직선은 평행하거나 동일합니다.")

import cv2
import torch
import numpy as np
import open3d as o3d
import pandas as pd
from Models.Depth_Anything.depth_anything_v2.dpt import DepthAnythingV2

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
HD_SIZE = (1280, 720)
rows = []

# 모델 로드
model_configs = {
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
}
encoder = 'vitl'
model = DepthAnythingV2(**model_configs[encoder])
model.load_state_dict(torch.load('/home/workspace/modules/depth_estimation/Models/Depth_Anything/checkpoints/depth_anything_v2_vitl.pth'))
model = model.to(DEVICE).eval()

# 이미지 불러오기
test_img = cv2.imread('/home/workspace/inputs/room.png')
resized_img = cv2.resize(test_img, HD_SIZE)
h, w = resized_img.shape[:2]

# 추정된 depth 계산
depth = model.infer_image(resized_img)

# 데이터 정규화화
depth_norm = (depth - depth.min()) / (depth.max() - depth.min())
depth_norm = 1.0 - depth_norm

points = [[676, 143], [195, 438], [1150, 411], [435, 290], [913, 277], [674, 283], [556, 216], [315, 364], [794, 210], [1031, 344], [672, 425], 
        #   [124, 300], [341, 171], [512, 84]
          ]
P = np.empty((0, 3), dtype=np.float32)  # (x, y, depth) 저장용 배열
for i in points:
    x = i[0]
    y = i[1]
    depth_value = depth_norm[y, x]
    P = np.vstack((P, np.array([[x, y, depth_value]], dtype=np.float32)))  # (1, 3)로 맞추기

Q = np.array([
    [0.0, -2.7, (2 * (3.3**2))**0.5],                                   # (0.0, -2.7, 4.666) 제일 멀리 떨어져 있는 바닥 좌표
    [-(3.3**2 / 2)**0.5, -2.7, (2 * (3.3**2))**0.5 / 2],                # (-2.334, -2.7, 2.333) 왼쪽 바닥 좌표
    [(3.3**2 / 2)**0.5, -2.7, (2 * (3.3**2))**0.5 / 2],                 # (2.334, -2.7, 2.333) 오른쪽 바닥 좌표
    [-((3.3**2 / 2)**0.5)/2, -2.7, 3 * ((2 * (3.3**2))**0.5) / 4],      # (-1.1669, -2.7, 3.5015) 바닥의 왼쪽 가운데 좌표
    [((3.3**2 / 2)**0.5)/2, -2.7, 3 * ((2 * (3.3**2))**0.5) / 4],       # (1.1669, -2.7, 3.5015) 바닥의 오른쪽 가운데 좌표
    [0, -2.7, 3 * ((2 * (3.3**2))**0.5) / 4],                           # (0.0, -2.7, 3.5015) 바닥의 위의 삼각형의 가운데 점
    [-((3.3**2 / 2)**0.5)/4, -2.7, 7 * ((2 * (3.3**2))**0.5) / 8],      # (-0.5834, -2.7, 4.0850) 왼쪽 가운데의 윗쪽 가운데 좌표
    [-3 * ((3.3**2 / 2)**0.5)/4, -2.7, 5 * ((2 * (3.3**2))**0.5) / 8],  # (-1.7503, -2.7, 2.9179) 왼쪽 가운데의 아래쪽 가운데 좌표
    [((3.3**2 / 2)**0.5)/4, -2.7, 7 * ((2 * (3.3**2))**0.5) / 8],       # (0.5834, -2.7, 4.0850) 오른쪽 가운데의 윗쪽 가운데 좌표
    [3 * ((3.3**2 / 2)**0.5)/4, -2.7, 5 * ((2 * (3.3**2))**0.5) / 8],   # (1.7503, -2.7, 2.9179) 오른쪽 가운데의 아래쪽 가운데 좌표
    [0, -2.7, (2*(3.3*3.3))**0.5],                                      # (0.0, -2.7, 4.666) 바닥 중심점

    # [-(3.3**2 / 2)**0.5, -1.8, (((3.3**2) / 2)**0.5)],         # (-2.334, -1.8, 2.333) 바닥의 위의 삼각형의 가운데 점
    # [-(3.3**2 / 2)**0.5 + (1.2**2 / 2)**0.5, -1.8, (((3.3**2) / 2)**0.5) + ((1.2**2 / 2)**0.5)],    # (-1.1669, -1.8, 3.5015) 바닥의 왼쪽 가운데 좌표
    # [-(3.3**2 / 2)**0.5 + (2.2**2 / 2)**0.5, -1.8, (((3.3**2) / 2)**0.5) + ((2.2**2 / 2)**0.5)],    # (-1.7503, -1.8, 2.9179) 바닥의 오른쪽 가운데 좌표
])

# 변환 행렬 W 계산: (x, y, d) → (X, Y, Z)
W = np.linalg.lstsq(P, Q, rcond=None)[0]  # W: shape (3, 3)
print(W)

xyz_map = np.zeros((h, w, 3))
for x in range(0, w):
    for y in range(0, h):
        # 픽셀 좌표 (x, y)에서 depth 값 가져오기
        depth_value = depth_norm[y, x] #255 - depth_norm[y, x]

        # 픽셀 좌표를 3D 좌표로 변환
        point_3d = np.array([x, y, depth_value])

        # 3D 좌표를 새로운 좌표계로 변환
        new_point = point_3d @ W
        xyz_map[y, x] = new_point

        # print(new_point)

        raw_depth = depth[y,x]
        norm_depth = depth_norm[y, x]
        X, Y, Z = new_point

        rows.append({
            'x': x,
            'y': y,
            'raw_depth': round(float(raw_depth), 4),
            'normalized_depth': round(float(norm_depth), 4),
            'X': round(float(X), 4),
            'Y': round(float(Y), 4),
            'Z': round(float(Z), 4)
        })



        # # 새로운 좌표 출력
        # print(f"Pixel ({x}, {y}) - Raw Estimated Depth: {depth[y, x]:.4f} / Normalized: {depth_norm[y, x]}  {new_point}")
df = pd.DataFrame(rows)
df.to_excel("calculate_w.xlsx", index=False)
# X, Y, Z = np.array([913, 277, 233]) @ W
# print(f"X: {X:.2f}, Y: {Y:.2f}, Z: {Z:.2f}")

points = xyz_map.reshape(-1, 3)
colors = resized_img.reshape(-1, 3) / 255.0

valid_mask = np.all(np.isfinite(points), axis=1)
points = points[valid_mask]
colors = colors[valid_mask]

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(colors)

o3d.io.write_point_cloud("calculate_w.ply", pcd)