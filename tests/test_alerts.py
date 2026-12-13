"""Tests for Jinja2 email rendering, event diffing, idempotency, dry-run previews, and mocked transports."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from gold_taa import alerts
from gold_taa.config import DASHBOARD_PAYLOAD_PATH


def _load_payload() -> Dict[str, Any]:
    assert DASHBOARD_PAYLOAD_PATH.exists(), "Live dashboard_payload.json required for template tests"
    return json.loads(DASHBOARD_PAYLOAD_PATH.read_text(encoding="utf-8"))


def _make_all_hold_payload(base: Dict[str, Any]) -> Dict[str, Any]:
    p = copy.deepcopy(base)
    p["composite"]["action"] = "HOLD"
    p["composite"]["metrics"]["current_action"] = "HOLD"
    for sig in p["signals"]:
        sig["metrics"]["current_action"] = "HOLD"
    p["latest_alerts"]["any_action_today"] = False
    p["latest_alerts"]["active_actions"] = []
    return p


def test_render_live_weekly_and_alert_jinja2_templates() -> None:
    """Both Kiva templates (email_weekly.html & email_alert.html) must render cleanly against live payload."""
    payload = _load_payload()

    weekly = alerts.render_weekly_email(payload)
    assert weekly.email_type == "weekly"
    assert weekly.should_send is True
    assert "WEEKLY DIGEST" in weekly.html
    assert "8-Signal Quantitative Scorecard" in weekly.html
    assert payload["meta"]["as_of_date"] in weekly.html
    assert payload["composite"]["tier"] in weekly.html
    assert "gold_taa_dashboard.html" in weekly.html

    alert_email = alerts.render_alert_email(payload)
    assert alert_email.email_type == "alert"
    assert len(alert_email.triggers) >= 1
    assert alert_email.should_send is True
    assert "EVENT-DRIVEN SIGNAL ALERT" in alert_email.html
    assert "SAFE_HAVEN_STRESS" in alert_email.html
    assert "EXIT" in alert_email.html
    assert "Full 8-Signal Ensemble Context" in alert_email.html


def test_event_diffing_silent_on_all_hold_and_fires_on_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Alert must stay silent when all signals are HOLD, and fire when a signal transitions."""
    calls: List[Dict[str, Any]] = []

    def _fake_smtp(recipient: str, subject: str, html: str, attachment_path: Any = None) -> str:
        calls.append({"recipient": recipient, "subject": subject, "attachment": attachment_path})
        return "mock_smtp_ok"

    monkeypatch.setattr(alerts, "send_via_smtp", _fake_smtp)

    base = _load_payload()
    hold_payload = _make_all_hold_payload(base)
    sig_state_path = tmp_path / "signal_state.json"
    hist_path = tmp_path / "alert_history.json"

    res_hold = alerts.dispatch_signal_alert(
        payload=hold_payload,
        recipient="test@example.com",
        mode="smtp",
        signal_state_path=sig_state_path,
        alert_history_path=hist_path,
        preview_path=tmp_path / "alert_preview.html",
    )
    assert res_hold["status"] == "skipped_no_triggers"
    assert res_hold["dispatched"] is False
    assert len(calls) == 0
    assert sig_state_path.exists()

    # Next trading day: TREND_MA_CROSS flips from SHORT (-1) to LONG (+1) -> BUY
    next_day = copy.deepcopy(hold_payload)
    next_day["meta"]["as_of_date"] = "2026-12-14"
    next_day["signals"][0]["metrics"]["current_state"] = 1
    next_day["signals"][0]["metrics"]["current_stance_label"] = "LONG"
    next_day["signals"][0]["metrics"]["current_action"] = "BUY"

    res_buy = alerts.dispatch_signal_alert(
        payload=next_day,
        recipient="test@example.com",
        mode="smtp",
        signal_state_path=sig_state_path,
        alert_history_path=hist_path,
        preview_path=tmp_path / "alert_preview.html",
    )
    assert res_buy["status"] == "sent"
    assert res_buy["dispatched"] is True
    assert "TREND_MA_CROSS:BUY" in res_buy["triggers"]
    assert len(calls) == 1


def test_alert_strict_idempotency_and_force_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running alert dispatch twice for the same date/triggers must send exactly once unless --force."""
    calls: List[str] = []

    def _fake_gmail(mode: str, recipient: str, subject: str, html: str, attachment_path: Any = None) -> str:
        calls.append(f"{mode}:{subject}")
        return "mock_gmail_ok"

    monkeypatch.setattr(alerts, "send_via_gmail_cli", _fake_gmail)

    payload = _load_payload()
    sig_state_path = tmp_path / "signal_state.json"
    hist_path = tmp_path / "alert_history.json"
    fake_dash = tmp_path / "gold_taa_dashboard.html"
    fake_dash.write_text("<html>dashboard</html>", encoding="utf-8")

    # First run dispatches
    r1 = alerts.dispatch_signal_alert(
        payload=payload,
        recipient="test@example.com",
        mode="draft",
        dashboard_path=fake_dash,
        signal_state_path=sig_state_path,
        alert_history_path=hist_path,
    )
    assert r1["dispatched"] is True
    assert r1["status"] == "draft_created"
    assert r1["attachment_path"] == str(fake_dash)
    assert len(calls) == 1

    # Second run on same date -> skipped_duplicate (0 dispatches)
    r2 = alerts.dispatch_signal_alert(
        payload=payload,
        recipient="test@example.com",
        mode="draft",
        dashboard_path=fake_dash,
        signal_state_path=sig_state_path,
        alert_history_path=hist_path,
    )
    assert r2["dispatched"] is False
    assert r2["is_duplicate"] is True
    assert r2["status"] == "skipped_duplicate"
    assert len(calls) == 1

    # Force override dispatches again
    r3 = alerts.dispatch_signal_alert(
        payload=payload,
        recipient="test@example.com",
        mode="draft",
        force=True,
        dashboard_path=fake_dash,
        signal_state_path=sig_state_path,
        alert_history_path=hist_path,
    )
    assert r3["dispatched"] is True
    assert len(calls) == 2

    # Verify persisted alert_history.json schema
    history = json.loads(hist_path.read_text(encoding="utf-8"))
    assert len(history) == 2
    assert history[0]["type"] == "alert"
    assert history[0]["as_of_date"] == payload["meta"]["as_of_date"]
    assert "timestamp_hkt" in history[0]


def test_weekly_digest_fires_on_all_hold_and_deduplicates_same_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Weekly digest must send even when all signals are HOLD, and deduplicate same-day repeat."""
    calls: List[str] = []

    def _fake_smtp(recipient: str, subject: str, html: str, attachment_path: Any = None) -> str:
        calls.append(subject)
        return "mock_smtp_ok"

    monkeypatch.setattr(alerts, "send_via_smtp", _fake_smtp)

    hold_payload = _make_all_hold_payload(_load_payload())
    sig_state_path = tmp_path / "signal_state.json"
    hist_path = tmp_path / "alert_history.json"

    r1 = alerts.dispatch_weekly_digest(
        payload=hold_payload,
        recipient="test@example.com",
        mode="smtp",
        signal_state_path=sig_state_path,
        alert_history_path=hist_path,
    )
    assert r1["dispatched"] is True
    assert r1["status"] == "sent"
    assert len(calls) == 1

    # Second weekly run same date -> skipped_duplicate
    r2 = alerts.dispatch_weekly_digest(
        payload=hold_payload,
        recipient="test@example.com",
        mode="smtp",
        signal_state_path=sig_state_path,
        alert_history_path=hist_path,
    )
    assert r2["dispatched"] is False
    assert r2["status"] == "skipped_duplicate"
    assert len(calls) == 1

    # Force re-send works
    r3 = alerts.dispatch_weekly_digest(
        payload=hold_payload,
        recipient="test@example.com",
        mode="smtp",
        force=True,
        signal_state_path=sig_state_path,
        alert_history_path=hist_path,
    )
    assert r3["dispatched"] is True
    assert len(calls) == 2


def test_dry_run_writes_previews_without_calling_transports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dry-run mode must write preview HTML files and never invoke Gmail CLI or SMTP."""
    def _forbidden(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("Transport must NOT be invoked in dry-run mode")

    monkeypatch.setattr(alerts, "send_via_gmail_cli", _forbidden)
    monkeypatch.setattr(alerts, "send_via_smtp", _forbidden)

    payload = _load_payload()
    weekly_preview = tmp_path / "previews" / "email_weekly_preview.html"
    alert_preview = tmp_path / "previews" / "email_alert_preview.html"

    rw = alerts.dispatch_weekly_digest(
        payload=payload,
        mode="dry-run",
        signal_state_path=tmp_path / "signal_state.json",
        alert_history_path=tmp_path / "alert_history.json",
        preview_path=weekly_preview,
    )
    ra = alerts.dispatch_signal_alert(
        payload=payload,
        mode="dry-run",
        signal_state_path=tmp_path / "signal_state.json",
        alert_history_path=tmp_path / "alert_history.json",
        preview_path=alert_preview,
    )

    assert rw["status"] == "preview_only" and rw["dispatched"] is False
    assert ra["status"] == "preview_only" and ra["dispatched"] is False
    assert weekly_preview.exists() and len(weekly_preview.read_text(encoding="utf-8")) > 5000
    assert alert_preview.exists() and len(alert_preview.read_text(encoding="utf-8")) > 5000


def test_smtp_transport_starttls_and_attachment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify send_via_smtp constructs MIME HTML + attachment and uses STARTTLS on port 587."""
    sent_messages: List[Any] = []
    events: List[str] = []

    class _DummySMTP:
        def __init__(self, host: str, port: int, timeout: int = 30) -> None:
            events.append(f"connect:{host}:{port}")

        def __enter__(self) -> "_DummySMTP":
            return self

        def __exit__(self, *args: Any) -> None:
            events.append("close")

        def ehlo(self) -> None:
            events.append("ehlo")

        def starttls(self, context: Any = None) -> None:
            events.append("starttls")

        def login(self, user: str, password: str) -> None:
            events.append(f"login:{user}")

        def send_message(self, msg: Any, to_addrs: Any = None) -> None:
            sent_messages.append((msg, to_addrs))

    monkeypatch.setattr(alerts.smtplib, "SMTP", _DummySMTP)
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "bot@example.com")
    monkeypatch.setenv("SMTP_PASS", "secret")

    dash = tmp_path / "gold_taa_dashboard.html"
    dash.write_text("<html><body>Gold Dashboard</body></html>", encoding="utf-8")

    out = alerts.send_via_smtp(
        recipient="dest@example.com",
        subject="Test Subject",
        html="<html><body>Email Body</body></html>",
        attachment_path=dash,
    )
    assert out == "smtp_sent:smtp.example.com:587->1_recipient(s)"
    assert "starttls" in events
    assert "login:bot@example.com" in events
    assert len(sent_messages) == 1
    msg, to_addrs = sent_messages[0]
    assert to_addrs == ["dest@example.com"]
    attachments = list(msg.iter_attachments())
    assert len(attachments) == 1
    assert attachments[0].get_filename() == "gold_taa_dashboard.html"


def test_multi_recipient_parsing_and_smtp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify comma/semicolon-separated multiple recipients parse, deduplicate, and send cleanly."""
    assert alerts.parse_recipients("alice@example.com; bob@example.com, ALICE@example.com ") == [
        "alice@example.com",
        "bob@example.com",
    ]

    captured: List[Any] = []

    class _DummySMTP:
        def __init__(self, host: str, port: int, timeout: int = 30) -> None:
            pass

        def __enter__(self) -> "_DummySMTP":
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def ehlo(self) -> None:
            pass

        def starttls(self, context: Any = None) -> None:
            pass

        def login(self, user: str, password: str) -> None:
            pass

        def send_message(self, msg: Any, to_addrs: Any = None) -> None:
            captured.append((msg["To"], to_addrs))

    monkeypatch.setattr(alerts.smtplib, "SMTP", _DummySMTP)
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "bot@example.com")
    monkeypatch.setenv("SMTP_PASS", "secret")

    out = alerts.send_via_smtp(
        recipient="alice@example.com, bob@example.com",
        subject="Multi Test",
        html="<html><body>Multi</body></html>",
    )
    assert out == "smtp_sent:smtp.example.com:587->2_recipient(s)"
    assert captured == [
        (
            "alice@example.com, bob@example.com",
            ["alice@example.com", "bob@example.com"],
        )
    ]
