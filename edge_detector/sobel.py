import cv2
import numpy as np
from .base import BaseEdgeDetector


class SobelEdgeDetector(BaseEdgeDetector):
    """Sobel 엣지 검출 (OpenCV)"""

    def __init__(self, ksize: int = 3, blur_ksize: int = 5):
        self.ksize = ksize
        self.blur_ksize = blur_ksize

    def detect(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        blurred = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)
        sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=self.ksize)
        sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=self.ksize)
        magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)
        edges = np.uint8(np.clip(magnitude, 0, 255))
        return edges
