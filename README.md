# edge-detector

OpenCV와 MediaPipe를 활용한 엣지 디텍션(윤곽선 검출) Python 패키지

## 지원 방법

| 방법 | 설명 | 백엔드 |
|------|------|--------|
| **Canny** | 가우시안 블러 + 이중 임계값 | OpenCV |
| **Sobel** | X·Y 방향 미분 결합 | OpenCV |
| **Laplacian** | 2차 미분 엣지 검출 | OpenCV |
| **MediaPipe** | Selfie Segmentation 경계 추출 | MediaPipe Tasks |

## 설치

```bash
git clone https://github.com/woojinChae-0419/edge-detection-pkg
cd edge-detection-pkg
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[mediapipe]"
```

## 빠른 시작

```python
from edge_detector import CannyEdgeDetector, MediaPipeEdgeDetector
import cv2

# 이미지 파일로 엣지 검출
detector = CannyEdgeDetector(threshold1=80, threshold2=160)
edges = detector.process_image("samples/shapes.png", output_path="output/result.png")

# MediaPipe 세그멘테이션 기반
mp_detector = MediaPipeEdgeDetector()
result = mp_detector.detect_with_overlay(cv2.imread("samples/shapes.png"))
cv2.imwrite("output/overlay.png", result)

# 웹캠 실시간 처리
detector.process_video(0)  # 0 = 기본 웹캠
```

## CLI 사용법

```bash
# 이미지 파일 처리
edge-detect samples/shapes.png -m canny -o output/result.png
edge-detect samples/shapes.png -m sobel
edge-detect samples/shapes.png -m mediapipe --t1 50 --t2 150

# 웹캠 실시간 (q 로 종료)
edge-detect -m canny
edge-detect 0 -m laplacian -o recorded.mp4
```

## 데모 실행

```bash
# 샘플 이미지 생성
python generate_samples.py

# 4가지 방법 비교 데모 (output/ 에 저장)
python demo.py
```

## 패키지 구조

```
edge_detector/
├── __init__.py         # 패키지 진입점
├── base.py             # 공통 이미지/비디오 처리 기반 클래스
├── canny.py            # Canny 엣지 검출
├── sobel.py            # Sobel 엣지 검출
├── laplacian.py        # Laplacian 엣지 검출
├── mediapipe_edge.py   # MediaPipe Tasks 기반 엣지 검출
└── cli.py              # CLI 진입점 (edge-detect 명령)
```

## 빌드

```bash
pip install build
python -m build
# dist/ 에 .whl, .tar.gz 생성됨
```

## 검출 결과 예시

`python demo.py` 실행 후 `output/` 폴더에서 확인:

- `*_canny.png` — Canny 엣지
- `*_sobel.png` — Sobel 엣지
- `*_laplacian.png` — Laplacian 엣지
- `*_mediapipe.png` — MediaPipe 세그멘테이션 경계
- `*_comparison.png` — 4가지 방법 비교 그리드

## 의존성

- `opencv-python >= 4.9`
- `numpy >= 1.24`
- `mediapipe >= 0.10` (선택)
