import cv2
import numpy as np
from pathlib import Path
from .base import BaseEdgeDetector

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _MP_AVAILABLE = True
except ImportError:
    _MP_AVAILABLE = False

# MediaPipe ImageSegmenter model (selfie segmentation)
_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
_MODEL_PATH = Path(__file__).parent / "selfie_segmenter.tflite"


def _download_model() -> bool:
    if _MODEL_PATH.exists():
        return True
    try:
        import urllib.request
        print(f"[MediaPipe] 모델 다운로드 중... {_MODEL_URL}")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print("[MediaPipe] 모델 다운로드 완료")
        return True
    except Exception as e:
        print(f"[MediaPipe] 모델 다운로드 실패: {e}  → Canny fallback 사용")
        return False


class MediaPipeEdgeDetector(BaseEdgeDetector):
    """
    MediaPipe ImageSegmenter(Tasks API) 기반 엣지 검출.
    배경/전경 경계를 Canny로 추출합니다.
    모델 다운로드 실패 시 Canny fallback.
    """

    def __init__(self, threshold1: int = 50, threshold2: int = 150):
        self.threshold1 = threshold1
        self.threshold2 = threshold2
        self._segmentor = None
        self._use_fallback = True

        if _MP_AVAILABLE and _download_model():
            try:
                base_options = mp_python.BaseOptions(model_asset_path=str(_MODEL_PATH))
                options = mp_vision.ImageSegmenterOptions(
                    base_options=base_options,
                    running_mode=mp_vision.RunningMode.IMAGE,
                    output_category_mask=True,
                )
                self._segmentor = mp_vision.ImageSegmenter.create_from_options(options)
                self._use_fallback = False
                print("[MediaPipe] ImageSegmenter 초기화 완료")
            except Exception as e:
                print(f"[MediaPipe] 초기화 실패: {e}  → Canny fallback 사용")

    def detect(self, image: np.ndarray) -> np.ndarray:
        if self._use_fallback or self._segmentor is None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, self.threshold1, self.threshold2)
            # 모폴로지로 선 보강
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            return cv2.dilate(edges, kernel, iterations=1)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._segmentor.segment(mp_image)
        mask = result.category_mask.numpy_view()
        mask_uint8 = (mask * 255).astype(np.uint8)

        blurred = cv2.GaussianBlur(mask_uint8, (7, 7), 0)
        edges = cv2.Canny(blurred, self.threshold1, self.threshold2)
        return edges

    def detect_with_overlay(self, image: np.ndarray) -> np.ndarray:
        """엣지를 원본 이미지 위에 빨간선으로 오버레이"""
        edges = self.detect(image)
        overlay = image.copy()
        overlay[edges > 0] = [0, 0, 255]
        return overlay

    def close(self):
        if self._segmentor:
            self._segmentor.close()
