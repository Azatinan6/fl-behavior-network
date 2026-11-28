import cv2


class VideoSource:
    def __init__(self, source=0, width=960, height=540):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Kamera/video kaynağı açılamadı (source={source}). "
                "macOS Kamera izinlerini veya config.yaml içindeki source değerini (0/1) kontrol et."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read_frame(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        # Webcam'de ayna etkisi (doğal kiosk deneyimi için)
        if isinstance(self.source, int):
            frame = cv2.flip(frame, 1)
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
