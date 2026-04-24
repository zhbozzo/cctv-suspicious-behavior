from __future__ import annotations

import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Dict, List

import requests


class AlertDispatcher:
    def __init__(self, config: Dict) -> None:
        self.telegram = config.get("telegram", {})
        self.email = config.get("email", {})
        self.timeout = float(config.get("timeout_seconds", 10))

    def send_event(self, event: Dict) -> List[str]:
        errors: List[str] = []
        message = self._build_message(event)

        if self.telegram.get("enabled", False):
            try:
                self._send_telegram(message, event)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"telegram: {exc}")

        if self.email.get("enabled", False):
            try:
                self._send_email(message, event)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"email: {exc}")

        return errors

    def _build_message(self, event: Dict) -> str:
        return (
            f"[CCTV ALERT] {event['event_type']}\n"
            f"time: {event['timestamp']}\n"
            f"track_id: {event['track_id']}\n"
            f"class: {event['class_name']}\n"
            f"score: {event['score']:.3f}\n"
            f"snapshot: {event['snapshot_path']}\n"
            f"clip: {event['clip_path']}\n"
            f"details: {event.get('details', {})}"
        )

    def _send_telegram(self, message: str, event: Dict) -> None:
        token = self.telegram.get("bot_token", "").strip()
        chat_id = str(self.telegram.get("chat_id", "")).strip()
        if not token or not chat_id:
            raise ValueError("Missing telegram bot_token/chat_id in config.")

        send_photo = bool(self.telegram.get("send_photo", True))
        snapshot = Path(event["snapshot_path"])
        base_url = f"https://api.telegram.org/bot{token}"

        if send_photo and snapshot.exists():
            url = f"{base_url}/sendPhoto"
            with snapshot.open("rb") as image_fp:
                response = requests.post(
                    url,
                    data={"chat_id": chat_id, "caption": message},
                    files={"photo": image_fp},
                    timeout=self.timeout,
                )
        else:
            url = f"{base_url}/sendMessage"
            response = requests.post(
                url,
                data={"chat_id": chat_id, "text": message},
                timeout=self.timeout,
            )

        response.raise_for_status()

    def _send_email(self, message: str, event: Dict) -> None:
        host = self.email.get("smtp_host", "").strip()
        port = int(self.email.get("smtp_port", 587))
        username = self.email.get("username", "").strip()
        password = self.email.get("password", "").strip()
        from_email = self.email.get("from_email", "").strip() or username
        to_email = self.email.get("to_email", "").strip()
        use_tls = bool(self.email.get("use_tls", True))

        if not host or not to_email:
            raise ValueError("Missing smtp_host/to_email in email config.")

        email_msg = EmailMessage()
        email_msg["Subject"] = f"CCTV ALERT: {event['event_type']}"
        email_msg["From"] = from_email
        email_msg["To"] = to_email
        email_msg.set_content(message)

        snapshot = Path(event["snapshot_path"])
        if snapshot.exists():
            email_msg.add_attachment(
                snapshot.read_bytes(),
                maintype="image",
                subtype="jpeg",
                filename=snapshot.name,
            )

        with smtplib.SMTP(host, port, timeout=self.timeout) as smtp:
            if use_tls:
                smtp.starttls()
            if username and password:
                smtp.login(username, password)
            smtp.send_message(email_msg)
