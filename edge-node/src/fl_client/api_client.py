import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import requests


class CoordinatorApiClient:
    def __init__(
        self,
        coordinator_url: str,
        node_name: str,
        site_code: str,
        credentials_path: str = ".node_credentials.json",
        alert_cooldown_seconds: float = 2.5,
    ):
        self.base_url = coordinator_url.rstrip("/")
        self.node_name = node_name
        self.site_code = site_code
        self.credentials_file = Path(credentials_path)
        self.alert_cooldown_seconds = alert_cooldown_seconds

        self.node_id: Optional[str] = None
        self.api_token: Optional[str] = None
        self.connected: bool = False
        self.sent_events_count: int = 0
        self._last_sent_at: float = 0.0

    def connect_or_register(self) -> bool:
        try:
            health = requests.get(f"{self.base_url}/api/v1/health", timeout=2.5)
            if health.status_code != 200:
                print(f"[WARN] Coordinator sağlık yanıtı beklenmedik: {health.status_code}")
                return False
        except requests.RequestException as exc:
            print(f"[WARN] Coordinator ({self.base_url}) erişilemiyor, çevrimdışı mod: {exc}")
            return False

        if self._load_credentials():
            self.connected = True
            print(f"[NET] Kayıtlı cihaz kimliği yüklendi: {self.node_name} (nodeId={self.node_id})")
            return True

        try:
            resp = requests.post(
                f"{self.base_url}/api/v1/nodes/register",
                json={"nodeName": self.node_name, "siteCode": self.site_code},
                timeout=3.0,
            )
            if resp.status_code == 201:
                data = resp.json()
                self.node_id = data["id"]
                self.api_token = data["apiToken"]
                self._save_credentials()
                self.connected = True
                print(f"[NET] Yeni cihaz sunucuya kaydedildi: {self.node_name} (nodeId={self.node_id})")
                return True
            else:
                print(f"[WARN] Cihaz kaydı başarısız ({resp.status_code}): {resp.text}")
                return False
        except requests.RequestException as exc:
            print(f"[WARN] Cihaz kaydı sırasında ağ hatası: {exc}")
            return False

    def fetch_latest_global_model(self) -> Optional[dict]:
        """Sunucudaki en güncel FedAvg global modelini indirir (henüz yoksa None döner)."""
        if not self.connected:
            return None
        try:
            resp = requests.get(f"{self.base_url}/api/v1/fl/global/latest", timeout=4.0)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 204:
                print("[FL] Sunucuda henüz global model yok; Tur 0 taban ağırlıklarıyla başlanıyor.")
                return None
            print(f"[WARN] Global model çekilemedi ({resp.status_code}): {resp.text}")
        except requests.RequestException as exc:
            print(f"[WARN] Global model isteğinde ağ hatası: {exc}")
        return None

    def submit_dp_update(
        self,
        base_round: int,
        sample_count: int,
        clip_norm: float,
        noise_multiplier: float,
        privatized_weights: Dict[str, list],
    ) -> Optional[dict]:
        """DP kırpılmış + gürültü eklenmiş ağırlıkları Spring Boot FedAvg motoruna yollar."""
        if not self.connected or not self.node_id or not self.api_token:
            return None

        payload = {
            "nodeId": self.node_id,
            "baseRound": int(base_round),
            "sampleCount": int(sample_count),
            "clipNorm": float(clip_norm),
            "noiseMultiplier": float(noise_multiplier),
            "weights": privatized_weights,
        }
        payload_kb = len(json.dumps(payload).encode("utf-8")) / 1024.0

        try:
            resp = requests.post(
                f"{self.base_url}/api/v1/fl/updates",
                headers={"X-Node-Token": self.api_token},
                json=payload,
                timeout=8.0,
            )
            if resp.status_code == 201:
                receipt = resp.json()
                status_msg = (
                    f"FEDAVG TAMAMLANDI -> Yeni Global Model: {receipt['globalModelVersion']}"
                    if receipt["aggregated"]
                    else f"Kuyrukta ({receipt['pendingCountForRound']}/{receipt['requiredNodes']} düğüm)"
                )
                print(
                    f"[FL -> SERVER] Tur {receipt['targetRound']} güncellemesi kabul edildi "
                    f"({payload_kb:.1f} KB) | {status_msg}"
                )
                return receipt
            else:
                print(f"[WARN] FL güncellemesi reddedildi ({resp.status_code}): {resp.text}")
        except requests.RequestException as exc:
            print(f"[WARN] FL güncellemesi gönderilirken ağ hatası: {exc}")
        return None

    def send_anomaly_async(
        self,
        model_version: str,
        anomaly_score: float,
        threshold_used: float,
        inference_latency_ms: float,
        question_id: str,
    ) -> bool:
        if not self.connected or not self.node_id or not self.api_token:
            return False

        now = time.time()
        if now - self._last_sent_at < self.alert_cooldown_seconds:
            return False
        self._last_sent_at = now

        payload = {
            "nodeId": self.node_id,
            "modelVersion": f"{model_version}|{question_id}",
            "anomalyScore": round(float(anomaly_score), 6),
            "thresholdUsed": round(float(threshold_used), 6),
            "inferenceLatencyMs": round(float(inference_latency_ms), 3),
            "detectedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }

        thread = threading.Thread(target=self._post_event, args=(payload,), daemon=True)
        thread.start()
        return True

    def _post_event(self, payload: dict) -> None:
        try:
            resp = requests.post(
                f"{self.base_url}/api/v1/events",
                headers={"X-Node-Token": self.api_token},
                json=payload,
                timeout=3.0,
            )
            if resp.status_code == 201:
                self.sent_events_count += 1
                print(
                    f"[ALERT -> SERVER] Kaydedildi (#{self.sent_events_count}) | "
                    f"score={payload['anomalyScore']:.4f} > thr={payload['thresholdUsed']:.4f} | "
                    f"latency={payload['inferenceLatencyMs']:.2f}ms | {payload['modelVersion']}"
                )
            else:
                print(f"[WARN] Event gönderimi reddedildi ({resp.status_code}): {resp.text}")
        except requests.RequestException as exc:
            print(f"[WARN] Event gönderiminde ağ hatası: {exc}")

    def _load_credentials(self) -> bool:
        if not self.credentials_file.exists():
            return False
        try:
            data = json.loads(self.credentials_file.read_text(encoding="utf-8"))
            if data.get("nodeName") == self.node_name and data.get("nodeId") and data.get("apiToken"):
                self.node_id = data["nodeId"]
                self.api_token = data["apiToken"]
                return True
        except (OSError, json.JSONDecodeError):
            pass
        return False

    def _save_credentials(self) -> None:
        data = {
            "nodeName": self.node_name,
            "siteCode": self.site_code,
            "nodeId": self.node_id,
            "apiToken": self.api_token,
        }
        self.credentials_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
