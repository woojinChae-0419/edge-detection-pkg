"""
demo.py — 모든 엣지 검출 방법 비교 데모
samples/ 폴더의 이미지에 4가지 방법을 적용하고 output/ 에 저장합니다.
"""
import cv2
import numpy as np
from pathlib import Path
from edge_detector import (
    CannyEdgeDetector,
    SobelEdgeDetector,
    LaplacianEdgeDetector,
    MediaPipeEdgeDetector,
)

Path("output").mkdir(exist_ok=True)

METHODS = {
    "canny":     CannyEdgeDetector(threshold1=80, threshold2=160),
    "sobel":     SobelEdgeDetector(),
    "laplacian": LaplacianEdgeDetector(),
    "mediapipe": MediaPipeEdgeDetector(),
}

images = list(Path("samples").glob("*.png")) + list(Path("samples").glob("*.jpg"))
if not images:
    print("[경고] samples/ 폴더에 이미지가 없습니다. generate_samples.py를 먼저 실행하세요.")
    exit(1)

for img_path in images:
    img = cv2.imread(str(img_path))
    name = img_path.stem

    results = {"original": cv2.resize(img, (320, 240))}

    for method_name, detector in METHODS.items():
        edges = detector.detect(img)
        # 그레이스케일을 BGR로 변환해서 나란히 표시
        if edges.ndim == 2:
            edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        else:
            edges_bgr = edges
        results[method_name] = cv2.resize(edges_bgr, (320, 240))
        # 개별 파일 저장
        cv2.imwrite(f"output/{name}_{method_name}.png", edges)
        print(f"  저장: output/{name}_{method_name}.png")

    # 2×3 그리드 합성 이미지 (원본 + 4가지)
    keys = ["original", "canny", "sobel", "laplacian", "mediapipe"]
    tiles = [results[k] for k in keys]
    blank = np.zeros_like(tiles[0])
    tiles.append(blank)  # 빈 칸으로 6칸 맞춤

    row1 = np.hstack(tiles[:3])
    row2 = np.hstack(tiles[3:])
    grid = np.vstack([row1, row2])

    # 라벨 추가
    labels = ["Original", "Canny", "Sobel", "Laplacian", "MediaPipe", ""]
    for idx, label in enumerate(labels):
        col = idx % 3
        row = idx // 3
        x = col * 320 + 10
        y = row * 240 + 30
        cv2.putText(grid, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2)

    out_path = f"output/{name}_comparison.png"
    cv2.imwrite(out_path, grid)
    print(f"[{name}] 비교 이미지 저장: {out_path}")

print("\n모든 엣지 검출 완료! output/ 폴더를 확인하세요.")
