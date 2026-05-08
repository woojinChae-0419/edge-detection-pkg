import cv2
import numpy as np
from pathlib import Path


class BaseEdgeDetector:
    def detect(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def process_image(self, input_path: str, output_path: str | None = None) -> np.ndarray:
        img = cv2.imread(input_path)
        if img is None:
            raise FileNotFoundError(f"이미지를 불러올 수 없습니다: {input_path}")
        result = self.detect(img)
        if output_path:
            cv2.imwrite(output_path, result)
            print(f"저장됨: {output_path}")
        return result

    def process_video(self, input_path: str | int, output_path: str | None = None) -> None:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError(f"비디오 소스를 열 수 없습니다: {input_path}")

        writer = None
        if output_path:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h), isColor=False)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                edges = self.detect(frame)
                if writer:
                    writer.write(edges)
                cv2.imshow(f"{self.__class__.__name__}", edges)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
