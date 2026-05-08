"""샘플 테스트 이미지 생성 스크립트"""
import cv2
import numpy as np
from pathlib import Path

Path("samples").mkdir(exist_ok=True)

# 1) 기하학적 도형 이미지
img1 = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.rectangle(img1, (50, 50), (200, 200), (255, 100, 50), -1)
cv2.circle(img1, (400, 240), 100, (50, 200, 255), -1)
cv2.ellipse(img1, (320, 380), (120, 60), 30, 0, 360, (100, 255, 100), -1)
cv2.line(img1, (0, 0), (640, 480), (255, 255, 0), 3)
cv2.putText(img1, "Edge Detection Test", (100, 440),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.imwrite("samples/shapes.png", img1)

# 2) 체커보드 패턴
img2 = np.zeros((480, 640), dtype=np.uint8)
for i in range(8):
    for j in range(10):
        if (i + j) % 2 == 0:
            img2[i*60:(i+1)*60, j*64:(j+1)*64] = 200
img2_color = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
cv2.imwrite("samples/checkerboard.png", img2_color)

# 3) 그라디언트 + 노이즈 이미지
img3 = np.zeros((480, 640, 3), dtype=np.uint8)
for x in range(640):
    img3[:, x] = [int(x * 255 / 640), int((640 - x) * 200 / 640), 100]
noise = np.random.randint(0, 40, img3.shape, dtype=np.uint8)
img3 = cv2.add(img3, noise)
cv2.rectangle(img3, (100, 100), (540, 380), (255, 255, 255), 4)
cv2.circle(img3, (320, 240), 80, (0, 0, 0), 3)
cv2.imwrite("samples/gradient.png", img3)

print("샘플 이미지 생성 완료: samples/shapes.png, checkerboard.png, gradient.png")
