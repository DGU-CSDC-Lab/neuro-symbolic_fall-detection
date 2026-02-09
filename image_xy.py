import cv2
import matplotlib.pyplot as plt

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Clicked at: ({x}, {y})")
        pixel_value = param[y, x]
        print(f"Pixel value: {pixel_value}")


# "C:\\docker_volume\\Fall_Detection\\test_stand.png"

img = cv2.imread("C:\\docker_volume\\Fall_Detection\\test_stand.png")
cv2.namedWindow('image', cv2.WINDOW_NORMAL)  # 창을 크기 조절 가능하게 설정
cv2.resizeWindow('image', 1280, 720)
cv2.imshow('image', img)
cv2.setMouseCallback('image', click_event)

cv2.waitKey(0)
cv2.destroyAllWindows()

# 
# (2028, 429)
# 오른쪽 바닥 (3450, 1233)
# 왼쪽 바닥 (585,1314)
