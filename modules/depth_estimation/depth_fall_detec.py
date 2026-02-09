import numpy as np
import cv2
import open3d as o3d
import os

def generate_point_cloud_simple(color, depth, fx, fy, cx, cy, depth_scale=1.0):
    h, w = depth.shape
    z = depth.astype(np.float32) / depth_scale

    x_coords, y_coords = np.meshgrid(np.arange(w), np.arange(h))

    x3d = (x_coords - cx) * z / fx
    y3d = (y_coords - cy) * z / fy
    z3d = z

    xyz = np.stack((x3d, -y3d, z3d), axis=2).reshape(-1, 3)  # -y로 상하 뒤집기 보정
    rgb = color.reshape(-1, 3) / 255.0

    valid = z3d.flatten() > 0
    return xyz[valid], rgb[valid]

def save_ply(xyz, rgb, filename):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz)
    pc.colors = o3d.utility.Vector3dVector(rgb)
    o3d.io.write_point_cloud(filename, pc, write_ascii=False, compressed=True)


# 입력 이미지 경로
rgb_path = 'test.png'           # 4K RGB 이미지
depth_path = 'depth_gray.png'   # HD 해상도의 Depth 이미지
output_path = 'test_pointcloud_gray.ply'     # 저장할 PLY 경로

# HD 해상도 설정
hd_size = (1280, 720)

# camera parameter
fx, fy = 366.193, 366.193
cx, cy = 256.684, 207.085
depth_scale = 1.0 


# rgb_p.cx:959.5
# rgb_p.cy:539.5
# rgb_p.fx:1081.37
# rgb_p.fy:1081.37



# depth_p.fx:366.193
# depth_p.fy:366.193
# depth_p.cx:256.684
# depth_p.cy:207.085


# RGB 이미지 로드 및 리사이즈
bgr_img = cv2.imread(rgb_path)
rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
rgb_resized = cv2.resize(rgb_img, hd_size)

# Depth 이미지 로드 (이미 HD 해상도)
depth_img = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)  # 1채널로 로드

# 포인트 클라우드 생성 및 저장
xyz, rgb = generate_point_cloud_simple(rgb_resized, depth_img, fx, fy, cx, cy, depth_scale)
save_ply(xyz, rgb, output_path)

print(f"Saved point cloud: {output_path}")
