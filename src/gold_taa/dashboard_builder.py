"""Build the self-contained interactive Gold TAA Signals HTML dashboard."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from gold_taa.config import (
    DASHBOARD_PAYLOAD_PATH,
    PROJECT_ROOT,
    STATE_DIR,
)

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "dashboard.html"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "dist" / "gold_taa_dashboard.html"
DEFAULT_ALERT_HISTORY_PATH = STATE_DIR / "alert_history.json"
DATA_PLACEHOLDER = "__DASHBOARD_DATA_JSON__"


def _sanitize_json_values(obj: Any) -> Any:
    """Recursively convert NaN/Infinity floats to None for strict JSON compliance."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_values(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_values(v) for v in obj]
    return obj


def _load_alert_history(alert_history_path: Optional[Path]) -> List[Dict[str, Any]]:
    """Load optional dispatched alert history from JSON if present."""
    if alert_history_path is None or not alert_history_path.exists():
        return []
    try:
        raw = json.loads(alert_history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        for key in ("history", "dispatches", "alerts", "events"):
            val = raw.get(key)
            if isinstance(val, list):
                return [item for item in val if isinstance(item, dict)]
        return [raw]
    return []


def _serialize_for_inline_script(data: Dict[str, Any]) -> str:
    """Serialize compact JSON safe for direct embedding inside an HTML <script> tag."""
    clean = _sanitize_json_values(data)
    dumped = json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # Prevent premature </script> termination and JS line-separator syntax issues
    return (
        dumped.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def build_dashboard(
    payload_path: Union[str, Path] = DASHBOARD_PAYLOAD_PATH,
    output_path: Union[str, Path] = DEFAULT_OUTPUT_PATH,
    alert_history_path: Optional[Union[str, Path]] = DEFAULT_ALERT_HISTORY_PATH,
    template_path: Union[str, Path] = TEMPLATE_PATH,
) -> Path:
    """Inject dashboard_payload.json (and optional alert_history.json) into dashboard.html.

    Args:
        payload_path: Path to processed dashboard_payload.json.
        output_path: Destination path for self-contained HTML dashboard.
        alert_history_path: Optional path to data/state/alert_history.json.
        template_path: Path to dashboard HTML template.

    Returns:
        Resolved Path to the generated HTML file.
    """
    payload_file = Path(payload_path)
    out_file = Path(output_path)
    tpl_file = Path(template_path)
    hist_file = Path(alert_history_path) if alert_history_path is not None else None

    if not payload_file.exists():
        raise FileNotFoundError(f"Dashboard payload not found: {payload_file}")
    if not tpl_file.exists():
        raise FileNotFoundError(f"Dashboard template not found: {tpl_file}")

    payload: Dict[str, Any] = json.loads(payload_file.read_text(encoding="utf-8"))
    if "alert_history" not in payload or not payload["alert_history"]:
        payload["alert_history"] = _load_alert_history(hist_file)

    template_html = tpl_file.read_text(encoding="utf-8")
    if DATA_PLACEHOLDER not in template_html:
        raise ValueError(f"Template {tpl_file} is missing placeholder {DATA_PLACEHOLDER}")

    compact_json = _serialize_for_inline_script(payload)
    rendered_html = template_html.replace(DATA_PLACEHOLDER, compact_json, 1)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(rendered_html, encoding="utf-8")
    if out_file.name == "gold_taa_dashboard.html":
        (out_file.parent / "index.html").write_text(rendered_html, encoding="utf-8")
    return out_file.resolve()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the self-contained Gold TAA Signals interactive HTML dashboard."
    )
    parser.add_argument("--payload", type=Path, default=DASHBOARD_PAYLOAD_PATH, help="Path to dashboard_payload.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output HTML path")
    parser.add_argument(
        "--alert-history",
        type=Path,
        default=DEFAULT_ALERT_HISTORY_PATH,
        help="Optional alert_history.json path",
    )
    args = parser.parse_args()

    out = build_dashboard(
        payload_path=args.payload,
        output_path=args.output,
        alert_history_path=args.alert_history,
    )
    size_kb = out.stat().st_size / 1024.0
    print(f"Built Gold TAA dashboard: {out} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
