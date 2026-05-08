"""CLI entry point: edge-detect command"""
import argparse
import os
import sys
import cv2
import numpy as np

_HAS_DISPLAY = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

from . import CannyEdgeDetector, SobelEdgeDetector, LaplacianEdgeDetector, MediaPipeEdgeDetector

DETECTORS = {
    "canny":      CannyEdgeDetector,
    "sobel":      SobelEdgeDetector,
    "laplacian":  LaplacianEdgeDetector,
    "mediapipe":  MediaPipeEdgeDetector,
}


def main():
    parser = argparse.ArgumentParser(
        prog="edge-detect",
        description="OpenCV / MediaPipe 엣지 검출 CLI",
    )
    parser.add_argument("source", nargs="?", default=None,
                        help="입력 이미지/영상 경로 (생략 시 웹캠 0번)")
    parser.add_argument("-m", "--method", choices=DETECTORS, default="canny",
                        help="엣지 검출 방법 (기본: canny)")
    parser.add_argument("-o", "--output", default=None,
                        help="출력 파일 경로 (생략 시 화면 표시만)")
    parser.add_argument("--t1", type=int, default=100, help="Canny threshold1")
    parser.add_argument("--t2", type=int, default=200, help="Canny threshold2")
    args = parser.parse_args()

    detector_cls = DETECTORS[args.method]
    if args.method == "canny":
        detector = detector_cls(threshold1=args.t1, threshold2=args.t2)
    else:
        detector = detector_cls()

    # 이미지 파일
    if args.source and not args.source.isdigit():
        img = cv2.imread(args.source)
        if img is None:
            print(f"[오류] 이미지를 열 수 없습니다: {args.source}", file=sys.stderr)
            sys.exit(1)
        edges = detector.detect(img)
        print(f"[{args.method.upper()}] 엣지 검출 완료  shape={edges.shape}")
        if args.output:
            cv2.imwrite(args.output, edges)
            print(f"저장됨: {args.output}")
        if _HAS_DISPLAY:
            cv2.imshow("Edge Detection", edges)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("[알림] 디스플레이 없음 — 결과를 -o 옵션으로 파일 저장하세요.")
    else:
        # 영상/웹캠
        source = int(args.source) if args.source and args.source.isdigit() else 0
        print(f"[{args.method.upper()}] 웹캠/비디오 스트리밍 시작  (q 로 종료)")
        detector.process_video(source, output_path=args.output)


if __name__ == "__main__":
    main()
