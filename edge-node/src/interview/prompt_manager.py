import time
from typing import Dict, List


class InterviewPromptManager:
    def __init__(self, questions: List[Dict], auto_advance_seconds: int = 12):
        self.questions = questions
        self.auto_advance_seconds = auto_advance_seconds
        self.current_idx = 0
        self.question_started_at = time.time()
        self.finished = False

        # Her soru için özet istatistikler (Adım 4'te anomali skoru da buraya eklenecek)
        self.stats = {
            q["id"]: {"frames": 0, "blinks": 0, "motion_sum": 0.0}
            for q in questions
        }
        self._was_blinking = False

    def current_question(self) -> Dict:
        return self.questions[self.current_idx]

    def remaining_seconds(self) -> float:
        elapsed = time.time() - self.question_started_at
        return max(0.0, self.auto_advance_seconds - elapsed)

    def update(self, motion_energy: float, is_blinking: bool) -> None:
        if self.finished:
            return

        q_id = self.current_question()["id"]
        st = self.stats[q_id]
        st["frames"] += 1
        st["motion_sum"] += motion_energy

        # Yükselen kenar kontrolü (tek göz kırpmayı 1 kez say)
        if is_blinking and not self._was_blinking:
            st["blinks"] += 1
        self._was_blinking = is_blinking

        if self.remaining_seconds() <= 0.0:
            self.next_question()

    def next_question(self) -> None:
        if self.current_idx + 1 < len(self.questions):
            self.current_idx += 1
            self.question_started_at = time.time()
        else:
            self.finished = True

    def print_session_summary(self) -> None:
        print("\n=== INTERVIEW BEHAVIORAL SUMMARY (ZERO RAW VIDEO STORED) ===")
        for q in self.questions:
            st = self.stats[q["id"]]
            avg_motion = st["motion_sum"] / max(st["frames"], 1)
            print(
                f"[{q['id']:14s}] frames={st['frames']:4d} | "
                f"blinks={st['blinks']:2d} | avg_motion={avg_motion:.4f} | {q['text']}"
            )
