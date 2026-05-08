"""
edge_detector — OpenCV & MediaPipe edge/contour detection package
"""

from .canny import CannyEdgeDetector
from .sobel import SobelEdgeDetector
from .laplacian import LaplacianEdgeDetector
from .mediapipe_edge import MediaPipeEdgeDetector

__version__ = "1.0.0"
__all__ = [
    "CannyEdgeDetector",
    "SobelEdgeDetector",
    "LaplacianEdgeDetector",
    "MediaPipeEdgeDetector",
]
