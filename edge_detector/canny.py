import cv2
import numpy as np
from .base import BaseEdgeDetector


class CannyEdgeDetector(BaseEdgeDetector):
    """Canny 엣지 검출 (OpenCV)"""

    def __init__(self, threshold1: int = 100, threshold2: int = 200,
                 blur_ksize: int = 5, aperture_size: int = 3):
        self.threshold1 = threshold1
        self.threshold2 = threshold2
        self.blur_ksize = blur_ksize
        self.aperture_size = aperture_size

    def detect(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        blurred = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)
        edges = cv2.Canny(blurred, self.threshold1, self.threshold2,
                          apertureSize=self.aperture_size)
        return edges
