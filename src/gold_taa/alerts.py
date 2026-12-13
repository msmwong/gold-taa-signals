"""Jinja2 email rendering, state diffing/idempotency, and Gmail CLI / SMTP dispatching."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import smtplib
import ssl
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from jinja2 import Environment, FileSystemLoader, select_autoescape

from gold_taa.config import (
    ALERT_HISTORY_PATH,
    DASHBOARD_HTML_PATH,
    DEFAULT_RECIPIENT_EMAIL,
    DEFAULT_TIMEZONE,
    PREVIEWS_DIR,
    SIGNAL_STATE_PATH,
    TEMPLATES_DIR,
)

MAX_ALERT_HISTORY_ENTRIES = 100
STANCE_BY_STATE: Dict[int, str] = {1: "LONG", 0: "FLAT", -1: "SHORT"}
VALID_MODES = ("dry-run", "draft", "send", "smtp")


@dataclass
class RenderedEmail:
    """Container for a rendered HTML email ready for preview or dispatch."""

    email_type: str  # "weekly" or "alert"
    as_of_date: str
    subject: str
    headline: str
    html: str
    triggers: List[Dict[str, Any]]
    fingerprint: str
    should_send: bool


def _now_hkt_str() -> str:
    return datetime.now(timezone.utc).astimezone(ZoneInfo(DEFAULT_TIMEZONE)).strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )


def _jinja_env(templates_dir: Path = TEMPLATES_DIR) -> Environment:
    return Environment(
        loader=FileSystemLoader(str(templates_dir)),
        autoescape=select_autoescape(["html", "xml"]),
    )


def load_json_state(path: Path, default: Any) -> Any:
    """Load JSON state file or return a deep copy of default if missing."""
    if not path.exists():
        return copy.deepcopy(default)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json_state(path: Path, data: Any) -> None:
    """Atomically write JSON state file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def _snapshot_signal_states(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Extract current signal + composite stance snapshot for persistence in signal_state.json."""
    comp = payload["composite"]
    sig_map: Dict[str, Dict[str, Any]] = {}
    for sig in payload["signals"]:
        m = sig["metrics"]
        sig_map[sig["id"]] = {
            "state": int(m["current_state"]),
            "stance_label": str(m["current_stance_label"]),
            "action": str(m["current_action"]),
            "last_signal_date": m.get("last_signal_date"),
        }
    return {
        "as_of_date": str(payload["meta"]["as_of_date"]),
        "updated_at_hkt": _now_hkt_str(),
        "composite": {
            "regime": int(comp["regime"]),
            "stance_label": str(comp["stance_label"]),
            "weight": float(comp["weight"]),
            "score": float(comp["score"]),
            "tier": str(comp["tier"]),
            "action": str(comp["action"]),
        },
        "signals": sig_map,
    }


def detect_triggered_transitions(
    payload: Dict[str, Any],
    prev_state: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Detect active BUY/SELL/EXIT transitions for as_of_date, enriched with previous_stance_label.

    Sources of triggers:
      1. Any signal or Composite whose current_action on as_of_date is BUY, SELL, or EXIT.
      2. If prev_state exists from an earlier trading date (prev_as_of < as_of_date) and a
         signal/Composite state changed since prev_state without firing on the exact last bar
         (e.g., if a prior daily alert run was missed), include that state diff too.
    """
    as_of_date = str(payload["meta"]["as_of_date"])
    prev_as_of = str(prev_state.get("as_of_date", "")) if prev_state else ""
    has_prior_day_state = bool(prev_state) and bool(prev_as_of) and (prev_as_of < as_of_date)

    triggers: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    # 1. Check Composite regime transition first
    comp = payload["composite"]
    comp_action = str(comp.get("action", "HOLD"))
    comp_regime = int(comp["regime"])
    prev_comp_info = (prev_state or {}).get("composite") if has_prior_day_state else None

    comp_prev_stance: Optional[str] = None
    if prev_comp_info is not None:
        comp_prev_stance = str(prev_comp_info.get("stance_label", "FLAT"))
    else:
        hist_weights = (comp.get("score_history_5y") or {}).get("weight") or []
        if len(hist_weights) >= 2 and hist_weights[-2] is not None:
            w_prev = float(hist_weights[-2])
            comp_prev_stance = "LONG" if w_prev > 0 else ("SHORT" if w_prev < 0 else "FLAT")

    comp_state_diff = (
        prev_comp_info is not None and int(prev_comp_info.get("regime", comp_regime)) != comp_regime
    )
    if comp_action in ("BUY", "SELL", "EXIT") or comp_state_diff:
        effective_action = (
            comp_action
            if comp_action in ("BUY", "SELL", "EXIT")
            else ("BUY" if comp_regime == 1 else ("SELL" if comp_regime == -1 else "EXIT"))
        )
        triggers.append(
            {
                "id": "COMPOSITE",
                "name": str(comp.get("name", "Composite Gold TAA Score")),
                "pillar": "Composite",
                "mandate": "TAA",
                "action": effective_action,
                "stance_label": str(comp["stance_label"]),
                "previous_stance_label": comp_prev_stance or "FLAT",
                "weight": float(comp["weight"]),
                "tier": str(comp["tier"]),
                "score": float(comp["score"]),
                "indicator": float(comp["score"]),
                "date": as_of_date,
            }
        )
        seen_ids.add("COMPOSITE")

    # 2. Check each of the 8 orthogonal signals
    prev_signals = (prev_state or {}).get("signals", {}) if has_prior_day_state else {}
    for sig in payload["signals"]:
        sid = str(sig["id"])
        m = sig["metrics"]
        act = str(m.get("current_action", "HOLD"))
        curr_state = int(m["current_state"])
        curr_stance = str(m["current_stance_label"])

        # Determine previous stance cleanly
        prev_stance: Optional[str] = None
        prev_sig_info = prev_signals.get(sid)
        if prev_sig_info is not None:
            prev_stance = str(prev_sig_info.get("stance_label", "FLAT"))
        else:
            hist_states = (sig.get("indicator_history") or {}).get("state") or []
            if len(hist_states) >= 2:
                prev_stance = STANCE_BY_STATE.get(int(hist_states[-2]), "FLAT")

        sig_state_diff = (
            prev_sig_info is not None and int(prev_sig_info.get("state", curr_state)) != curr_state
        )

        if (act in ("BUY", "SELL", "EXIT") or sig_state_diff) and sid not in seen_ids:
            effective_action = (
                act
                if act in ("BUY", "SELL", "EXIT")
                else ("BUY" if curr_state == 1 else ("SELL" if curr_state == -1 else "EXIT"))
            )
            triggers.append(
                {
                    "id": sid,
                    "name": str(sig["name"]),
                    "pillar": str(sig["pillar"]),
                    "mandate": str(sig["mandate"]),
                    "action": effective_action,
                    "stance_label": curr_stance,
                    "previous_stance_label": prev_stance or "FLAT",
                    "indicator": m.get("current_indicator_value"),
                    "date": as_of_date,
                }
            )
            seen_ids.add(sid)

    return triggers


def _prepare_template_context(
    payload: Dict[str, Any],
    subject: str,
    headline: str,
    active_actions: List[Dict[str, Any]],
    dashboard_path: Optional[Path] = DASHBOARD_HTML_PATH,
) -> Dict[str, Any]:
    """Build complete Jinja2 context matching both email_weekly.html and email_alert.html."""
    safe_signals = copy.deepcopy(payload["signals"])
    for sig in safe_signals:
        if sig.get("metrics", {}).get("profit_factor") is None:
            sig["metrics"]["profit_factor"] = 0.0

    safe_comp = copy.deepcopy(payload["composite"])
    if safe_comp.get("metrics", {}).get("profit_factor") is None:
        safe_comp["metrics"]["profit_factor"] = 0.0

    snap = payload["market_snapshot"]
    dash_name = dashboard_path.name if dashboard_path is not None else "gold_taa_dashboard.html"

    return {
        "meta": payload["meta"],
        "market_snapshot": snap,
        "snap": snap,
        "composite": safe_comp,
        "benchmark": payload["benchmark"],
        "signals": safe_signals,
        "latest_alerts": payload.get("latest_alerts", {}),
        "active_actions": active_actions,
        "subject": subject,
        "headline": headline,
        "generated_hkt": _now_hkt_str(),
        "dashboard_filename": dash_name,
        "dashboard_url": payload.get("meta", {}).get("dashboard_url") or "https://msmwong.github.io/gold-taa-signals/",
    }


def _compute_fingerprint(email_type: str, as_of_date: str, triggers: List[Dict[str, Any]]) -> str:
    raw = json.dumps(
        {
            "type": email_type,
            "as_of_date": as_of_date,
            "triggers": [
                {"id": t["id"], "action": t["action"], "stance": t["stance_label"]}
                for t in triggers
            ],
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def render_weekly_email(
    payload: Dict[str, Any],
    templates_dir: Path = TEMPLATES_DIR,
    dashboard_path: Optional[Path] = DASHBOARD_HTML_PATH,
) -> RenderedEmail:
    """Render Kiva's Monday 07:30 HKT weekly digest template (email_weekly.html)."""
    as_of = str(payload["meta"]["as_of_date"])
    comp = payload["composite"]
    active_actions = detect_triggered_transitions(payload, prev_state=None)

    subject = (
        f"[Gold TAA Weekly Digest {as_of}] {comp['tier']} "
        f"({comp['score']:+.3f} | {comp['stance_label']} {comp['weight'] * 100:+.0f}%)"
    )
    headline = f"Weekly Bullion Quantitative Briefing — {comp['tier']}"
    ctx = _prepare_template_context(
        payload=payload,
        subject=subject,
        headline=headline,
        active_actions=active_actions,
        dashboard_path=dashboard_path,
    )
    html = _jinja_env(templates_dir).get_template("email_weekly.html").render(**ctx)
    fp = _compute_fingerprint("weekly", as_of, [])
    return RenderedEmail(
        email_type="weekly",
        as_of_date=as_of,
        subject=subject,
        headline=headline,
        html=html,
        triggers=active_actions,
        fingerprint=fp,
        should_send=True,
    )


def render_alert_email(
    payload: Dict[str, Any],
    prev_state: Optional[Dict[str, Any]] = None,
    templates_dir: Path = TEMPLATES_DIR,
    dashboard_path: Optional[Path] = DASHBOARD_HTML_PATH,
) -> RenderedEmail:
    """Render Kiva's event-driven signal transition alert template (email_alert.html)."""
    as_of = str(payload["meta"]["as_of_date"])
    comp = payload["composite"]
    triggers = detect_triggered_transitions(payload, prev_state=prev_state)

    if triggers:
        tags = ", ".join(f"{t['id']}:{t['action']}" for t in triggers[:4])
        if len(triggers) > 4:
            tags += f" +{len(triggers) - 4}"
        subject = f"[Gold TAA Signal Alert {as_of}] {tags} | Composite {comp['score']:+.3f}"
        n = len(triggers)
        headline = f"{n} Signal Transition{'s' if n != 1 else ''} Triggered"
    else:
        subject = f"[Gold TAA Status {as_of}] No Active Transitions (All HOLD)"
        headline = "No Signal Transitions Triggered"

    ctx = _prepare_template_context(
        payload=payload,
        subject=subject,
        headline=headline,
        active_actions=triggers,
        dashboard_path=dashboard_path,
    )
    html = _jinja_env(templates_dir).get_template("email_alert.html").render(**ctx)
    fp = _compute_fingerprint("alert", as_of, triggers)
    return RenderedEmail(
        email_type="alert",
        as_of_date=as_of,
        subject=subject,
        headline=headline,
        html=html,
        triggers=triggers,
        fingerprint=fp,
        should_send=len(triggers) > 0,
    )


def parse_recipients(recipient: str) -> List[str]:
    """Parse comma-, semicolon-, or newline-separated recipient emails into a deduplicated list."""
    raw = (recipient or "").replace(";", ",").replace("\n", ",")
    seen: set[str] = set()
    result: List[str] = []
    for part in raw.split(","):
        addr = part.strip()
        if addr and addr.lower() not in seen:
            seen.add(addr.lower())
            result.append(addr)
    return result


def send_via_gmail_cli(
    mode: str,
    recipient: str,
    subject: str,
    html: str,
    attachment_path: Optional[Path] = None,
) -> str:
    """Dispatch HTML email via local authenticated `gmail` CLI (`draft` or `send`)."""
    if mode not in ("draft", "send"):
        raise ValueError(f"Gmail CLI transport only supports 'draft' or 'send', got: {mode}")

    gmail_bin = shutil.which("gmail")
    if not gmail_bin:
        raise RuntimeError("Gmail CLI not found on PATH")

    recipients = parse_recipients(recipient or DEFAULT_RECIPIENT_EMAIL)
    if not recipients:
        raise ValueError("At least one recipient email address is required")
    to_arg = ",".join(recipients)

    has_attachment = attachment_path is not None and attachment_path.exists()

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html)
        tmp_path = Path(tmp.name)

    try:
        if mode == "draft":
            cmd = [
                gmail_bin,
                "mutate",
                "create-draft",
                "--to",
                to_arg,
                "--subject",
                subject,
                "--body-file",
                str(tmp_path),
                "--html",
            ]
            if has_attachment:
                cmd.extend(["--file", str(attachment_path)])
        else:
            if has_attachment:
                cmd = [
                    gmail_bin,
                    "mutate",
                    "send-with-attachment",
                    "--to",
                    to_arg,
                    "--subject",
                    subject,
                    "--body-file",
                    str(tmp_path),
                    "--html",
                    "--file",
                    str(attachment_path),
                ]
            else:
                cmd = [
                    gmail_bin,
                    "mutate",
                    "send",
                    "--to",
                    to_arg,
                    "--subject",
                    subject,
                    "--body-file",
                    str(tmp_path),
                    "--html",
                ]

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"gmail CLI failed (exit {proc.returncode}): {proc.stderr or proc.stdout}"
            )
        return proc.stdout.strip()
    finally:
        tmp_path.unlink(missing_ok=True)


def send_via_smtp(
    recipient: str,
    subject: str,
    html: str,
    attachment_path: Optional[Path] = None,
) -> str:
    """Dispatch HTML email with optional HTML dashboard attachment over SMTP STARTTLS / SSL."""
    host = os.environ.get("SMTP_HOST", "").strip()
    port_str = os.environ.get("SMTP_PORT", "587").strip() or "587"
    user = os.environ.get("SMTP_USER", "").strip()
    password = os.environ.get("SMTP_PASS", "").strip()
    env_to = os.environ.get("ALERT_TO_EMAIL", "").strip()
    recipients = parse_recipients(recipient or env_to or DEFAULT_RECIPIENT_EMAIL or user)

    if not host or not user or not password:
        raise RuntimeError(
            "Missing SMTP environment variables (SMTP_HOST, SMTP_USER, SMTP_PASS required for --mode smtp)"
        )
    if not recipients:
        raise ValueError("At least one recipient email address is required")

    final_recipient = ", ".join(recipients)
    port = int(port_str)
    msg = EmailMessage()
    msg["From"] = user
    msg["To"] = final_recipient
    msg["Subject"] = subject
    msg.set_content("This Gold TAA briefing requires an HTML-capable email client.")
    msg.add_alternative(html, subtype="html")

    if attachment_path is not None and attachment_path.exists():
        data = attachment_path.read_bytes()
        msg.add_attachment(
            data,
            maintype="text",
            subtype="html",
            filename=attachment_path.name,
        )

    tls_ctx = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, context=tls_ctx, timeout=30) as server:
            server.login(user, password)
            server.send_message(msg, to_addrs=recipients)
    else:
        with smtplib.SMTP(host, port, timeout=30) as server:
            server.ehlo()
            server.starttls(context=tls_ctx)
            server.ehlo()
            server.login(user, password)
            server.send_message(msg, to_addrs=recipients)

    return f"smtp_sent:{host}:{port}->{len(recipients)}_recipient(s)"


def _is_already_dispatched(
    history: List[Dict[str, Any]],
    email: RenderedEmail,
) -> bool:
    """Check alert_history.json for prior successful dispatch of the same event/date."""
    for entry in history:
        if entry.get("status") not in ("sent", "draft_created"):
            continue
        if entry.get("type") != email.email_type:
            continue
        if email.email_type == "weekly":
            if entry.get("as_of_date") == email.as_of_date:
                return True
        else:
            if (
                entry.get("as_of_date") == email.as_of_date
                and entry.get("fingerprint") == email.fingerprint
            ):
                return True
    return False


def _append_history(
    history_path: Path,
    history: List[Dict[str, Any]],
    email: RenderedEmail,
    mode: str,
    status: str,
    recipient: str,
) -> None:
    count = len(parse_recipients(recipient))
    history.append(
        {
            "timestamp_hkt": _now_hkt_str(),
            "type": email.email_type,
            "as_of_date": email.as_of_date,
            "subject": email.subject,
            "fingerprint": email.fingerprint,
            "triggers": [
                {
                    "id": t["id"],
                    "action": t["action"],
                    "stance_label": t["stance_label"],
                    "previous_stance_label": t.get("previous_stance_label"),
                }
                for t in email.triggers
            ],
            "mode": mode,
            "recipient": f"{count} configured recipient(s)" if count else "configured recipient",
            "status": status,
        }
    )
    save_json_state(history_path, history[-MAX_ALERT_HISTORY_ENTRIES:])


def _execute_dispatch(
    email: RenderedEmail,
    payload: Dict[str, Any],
    recipient: str,
    mode: str,
    force: bool,
    dashboard_path: Optional[Path],
    signal_state_path: Path,
    alert_history_path: Path,
    preview_path: Path,
) -> Dict[str, Any]:
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'; expected one of {VALID_MODES}")

    history: List[Dict[str, Any]] = load_json_state(alert_history_path, default=[])
    is_dup = _is_already_dispatched(history, email)
    has_attachment = dashboard_path is not None and dashboard_path.exists()

    rec_count = len(parse_recipients(recipient))
    result: Dict[str, Any] = {
        "type": email.email_type,
        "mode": mode,
        "recipient": f"{rec_count} configured recipient(s)" if rec_count else "configured recipient",
        "as_of_date": email.as_of_date,
        "subject": email.subject,
        "fingerprint": email.fingerprint,
        "trigger_count": len(email.triggers),
        "triggers": [f"{t['id']}:{t['action']}" for t in email.triggers],
        "should_send": email.should_send,
        "is_duplicate": is_dup,
        "attachment_path": str(dashboard_path) if has_attachment else None,
        "preview_path": None,
        "dispatched": False,
        "status": "preview_only",
    }

    if mode == "dry-run":
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        preview_path.write_text(email.html, encoding="utf-8")
        result["preview_path"] = str(preview_path)
        return result

    if not email.should_send and not force:
        result["status"] = "skipped_no_triggers"
        # Still record current baseline state if signal_state.json does not exist yet
        if not signal_state_path.exists():
            save_json_state(signal_state_path, _snapshot_signal_states(payload))
        return result

    if is_dup and not force:
        result["status"] = "skipped_duplicate"
        return result

    attach = dashboard_path if has_attachment else None
    if mode in ("draft", "send"):
        cli_out = send_via_gmail_cli(
            mode=mode,
            recipient=recipient,
            subject=email.subject,
            html=email.html,
            attachment_path=attach,
        )
        status = "draft_created" if mode == "draft" else "sent"
        result["transport_output"] = cli_out
    else:
        smtp_out = send_via_smtp(
            recipient=recipient,
            subject=email.subject,
            html=email.html,
            attachment_path=attach,
        )
        status = "sent"
        result["transport_output"] = smtp_out

    result["dispatched"] = True
    result["status"] = status

    save_json_state(signal_state_path, _snapshot_signal_states(payload))
    _append_history(alert_history_path, history, email, mode, status, recipient)
    return result


def dispatch_weekly_digest(
    payload: Dict[str, Any],
    recipient: str = DEFAULT_RECIPIENT_EMAIL,
    mode: str = "dry-run",
    force: bool = False,
    dashboard_path: Optional[Path] = DASHBOARD_HTML_PATH,
    templates_dir: Path = TEMPLATES_DIR,
    signal_state_path: Path = SIGNAL_STATE_PATH,
    alert_history_path: Path = ALERT_HISTORY_PATH,
    preview_path: Path = PREVIEWS_DIR / "email_weekly_preview.html",
) -> Dict[str, Any]:
    """Render and dispatch Monday 07:30 HKT weekly digest email."""
    email = render_weekly_email(
        payload=payload,
        templates_dir=templates_dir,
        dashboard_path=dashboard_path,
    )
    return _execute_dispatch(
        email=email,
        payload=payload,
        recipient=recipient,
        mode=mode,
        force=force,
        dashboard_path=dashboard_path,
        signal_state_path=signal_state_path,
        alert_history_path=alert_history_path,
        preview_path=preview_path,
    )


def dispatch_signal_alert(
    payload: Dict[str, Any],
    recipient: str = DEFAULT_RECIPIENT_EMAIL,
    mode: str = "dry-run",
    force: bool = False,
    dashboard_path: Optional[Path] = DASHBOARD_HTML_PATH,
    templates_dir: Path = TEMPLATES_DIR,
    signal_state_path: Path = SIGNAL_STATE_PATH,
    alert_history_path: Path = ALERT_HISTORY_PATH,
    preview_path: Path = PREVIEWS_DIR / "email_alert_preview.html",
) -> Dict[str, Any]:
    """Detect BUY/SELL/EXIT transitions vs persisted state and dispatch alert idempotently."""
    prev_state: Optional[Dict[str, Any]] = load_json_state(signal_state_path, default=None)
    email = render_alert_email(
        payload=payload,
        prev_state=prev_state,
        templates_dir=templates_dir,
        dashboard_path=dashboard_path,
    )
    return _execute_dispatch(
        email=email,
        payload=payload,
        recipient=recipient,
        mode=mode,
        force=force,
        dashboard_path=dashboard_path,
        signal_state_path=signal_state_path,
        alert_history_path=alert_history_path,
        preview_path=preview_path,
    )


def dispatch_alert(
    payload: Dict[str, Any],
    recipient: str = DEFAULT_RECIPIENT_EMAIL,
    mode: str = "dry-run",
    force: bool = False,
    force_summary: bool = False,
    state_path: Path = ALERT_HISTORY_PATH,
    preview_path: Path = PREVIEWS_DIR / "email_alert_preview.html",
) -> Dict[str, Any]:
    """Backward-compatible wrapper around dispatch_signal_alert / dispatch_weekly_digest."""
    if force_summary:
        return dispatch_weekly_digest(
            payload=payload,
            recipient=recipient,
            mode=mode,
            force=force,
            alert_history_path=state_path,
            preview_path=preview_path,
        )
    return dispatch_signal_alert(
        payload=payload,
        recipient=recipient,
        mode=mode,
        force=force,
        alert_history_path=state_path,
        preview_path=preview_path,
    )
