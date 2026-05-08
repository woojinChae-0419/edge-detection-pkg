import cv2
import numpy as np
from .base import BaseEdgeDetector


class LaplacianEdgeDetector(BaseEdgeDetector):
    """Laplacian 엣지 검출 (OpenCV)"""

    def __init__(self, ksize: int = 3, blur_ksize: int = 5):
        self.ksize = ksize
        self.blur_ksize = blur_ksize

    def detect(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        blurred = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)
        lap = cv2.Laplacian(blurred, cv2.CV_64F, ksize=self.ksize)
        edges = np.uint8(np.clip(np.abs(lap), 0, 255))
        return edges
