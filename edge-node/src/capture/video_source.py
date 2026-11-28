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
        # Bazı Windows kameraları istenen çözünürlüğü yok sayıp 640x480 döndürür;
        # HUD yazıları kırpılmasın diye kareyi her zaman hedef boyuta getiriyoruz.
        self.target_size = (width, height)

    def read_frame(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        if (frame.shape[1], frame.shape[0]) != self.target_size:
            frame = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)
        # Webcam'de ayna etkisi (doğal kiosk deneyimi için)
        if isinstance(self.source, int):
            frame = cv2.flip(frame, 1)
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
