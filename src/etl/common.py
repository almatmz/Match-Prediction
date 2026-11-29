"""Source contracts, HTTP retry policy, and immutable raw capture."""

import hashlib
import json
import logging
from datetime import datetime, timezone
from io import BytesIO
from uuid import uuid4

import httpx
import pandas as pd
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.config import get_settings

log = logging.getLogger(__name__)


class SourceSchemaError(ValueError):
    """An upstream schema changed or required data is missing."""


class SourceUnavailableError(RuntimeError):
    """An upstream returns a maintenance page rather than its actual dataset."""


def utcnow() -> datetime:
    """Timezone-aware wall time for real observations."""
    return datetime.now(timezone.utc)


def require_columns(frame: pd.DataFrame, columns: set[str], source: str) -> None:
    """Validate only documented required columns, allow optional-era columns."""
    missing = columns - set(frame.columns)
    if missing:
        raise SourceSchemaError(f"{source}: missing columns {sorted(missing)}")


def retryable(exc: BaseException) -> bool:
    """Retry transport failures, rate limits and server errors, never 404/schema errors."""
    return isinstance(exc, httpx.TransportError) or (
        isinstance(exc, httpx.HTTPStatusError)
        and (exc.response.status_code == 429 or exc.response.status_code >= 500)
    )


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, max=16),
    retry=retry_if_exception(retryable),
    reraise=True,
)
def download(
    url: str, source: str, suffix: str = "json", headers: dict[str, str] | None = None
) -> tuple[bytes, datetime]:
    """Fetch and persist bytes plus URL, observation time and SHA256 manifest."""
    settings = get_settings()
    with httpx.Client(
        timeout=settings.http_timeout,
        follow_redirects=True,
        headers={"User-Agent": "PitchPulseML/1.0 (research; public data)", **(headers or {})},
    ) as client:
        response = client.get(url)
        response.raise_for_status()
    captured = utcnow()
    root = settings.data_dir / "raw" / source
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{captured:%Y%m%dT%H%M%S}_{uuid4().hex[:10]}.{suffix}"
    path.write_bytes(response.content)
    path.with_suffix(path.suffix + ".meta.json").write_text(
        json.dumps(
            {
                "url": url,
                "recorded_at": captured.isoformat(),
                "sha256": hashlib.sha256(response.content).hexdigest(),
                "bytes": len(response.content),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log.info("Captured %s: %d bytes", source, len(response.content))
    return response.content, captured


def read_csv(payload: bytes) -> pd.DataFrame:
    """Handle UTF-8 BOM and older Football-Data Latin-1 files."""
    try:
        return pd.read_csv(BytesIO(payload), encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(BytesIO(payload), encoding="latin-1", low_memory=False)


def optional_number(value: object) -> float | None:
    """Convert missing optional source fields to SQL NULL, not fabricated zeros."""
    if value is None or pd.isna(value):
        return None
    result = float(value)
    return result if pd.notna(result) else None


def current_season(now: datetime | None = None) -> int:
    """EPL season start year, with July as rollover boundary."""
    value = now or utcnow()
    return value.year if value.month >= 7 else value.year - 1


def season_name(start: int) -> str:
    """Database/FPL GitHub representation, e.g. 2024-25."""
    return f"{start}-{(start + 1) % 100:02d}"
