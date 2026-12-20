# Copyright 2026
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Decoupled Rate Card Management for LLM & Tool Pricing.

Allows organizations and users to customize pricing without modifying code:
1. JSON / YAML files (local or network path).
2. Remote HTTP/HTTPS URL (e.g., enterprise pricing service or GCS bucket).
3. Environment variables (ADK_FINOPS_RATE_CARD_PATH, ADK_FINOPS_DISCOUNT_PERCENT).
4. Programmatic registration for custom or fine-tuned models.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import os
import re
import ssl
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from ._version import __version__
from .rates import DEFAULT_RATES_FILE

logger = logging.getLogger("adk_finops.rate_card")

DEFAULT_REMOTE_RATE_CARD_URL = (
    "https://raw.githubusercontent.com/dmoonat/adk-finops/main/src/adk_finops/rates/default_rates.json"
)
DEFAULT_REMOTE_CACHE_TTL_SECONDS = 86400  # 24 hours
DEFAULT_REMOTE_CACHE_PATH = Path.home() / ".cache" / "adk-finops" / "remote_rates.json"


MAX_HTTP_RESPONSE_BYTES = 15 * 1024 * 1024  # 15 MB ceiling for remote rate card / pricing JSON
_BLOCKED_METADATA_HOSTS = frozenset({
    "169.254.169.254",
    "metadata.google.internal",
    "metadata",
    "100.100.100.200",
    "fd00:ec2::254",
})

_DISTINCT_MODEL_QUALIFIERS = (
    "lite",
    "mini",
    "nano",
    "tts",
    "transcribe",
    "audio",
    "embed",
    "embedding",
    "vision",
    "moderation",
    "realtime",
    "live",
    "image",
    "video",
)
_VERTEX_LOCATION_RE = re.compile(r"/locations/([a-z0-9_-]+)/", re.IGNORECASE)
_GOOGLE_GROUNDING_TOOLS = frozenset({
    "vertex_grounding_google_search",
    "google_search",
    "googlesearchtool",
    "vertex_grounding_maps",
    "google_maps",
    "google_maps_grounding",
    "vertex_grounding_private",
    "vertex_search",
    "vertex_ai_search",
    "groundingtool",
    "web_grounding_enterprise",
    "enterprise_web_search",
    "enterprisewebsearchtool",
})


def _create_ssl_context() -> ssl.SSLContext:
    """Creates an SSL context using certifi CA bundle if available."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _is_blocked_metadata_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Checks whether an IPv4/IPv6 address resolves to link-local or cloud metadata space."""
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            return _is_blocked_metadata_ip(ip_obj.ipv4_mapped)
        if ip_obj.is_link_local or str(ip_obj).lower() == "fd00:ec2::254":
            return True
        return False
    # IPv4 link-local 169.254.0.0/16 or Alibaba Cloud metadata 100.100.100.200
    if ip_obj.is_link_local or str(ip_obj) == "100.100.100.200":
        return True
    return False


def _validate_http_url(url: str, *, allow_http: bool = True) -> str:
    """Validates that a URL uses an allowed HTTP(S) scheme and is not a file:// or cloud metadata SSRF target."""
    cleaned = (url or "").strip()
    parsed = urllib.parse.urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    allowed_schemes = ("https", "http") if allow_http else ("https",)
    if scheme not in allowed_schemes:
        raise ValueError(
            f"Unsupported or unsafe URL scheme '{scheme}' in '{cleaned}'. Only {allowed_schemes} are permitted."
        )
    raw_host = (parsed.hostname or "").strip()
    host = raw_host.rstrip(".").lower()
    if not host:
        raise ValueError(f"URL '{cleaned}' is missing a valid hostname.")
    if host in _BLOCKED_METADATA_HOSTS or host.startswith("169.254."):
        raise ValueError(f"Access to cloud metadata host '{raw_host}' is blocked for security.")

    # Check standard IPv4/IPv6 literals, integer IPv4 literals, and hex/octal IPv4 encodings
    ip_candidate: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        ip_candidate = ipaddress.ip_address(host)
    except ValueError:
        if host.isdigit():
            val = int(host, 10)
            if 0 <= val <= 0xFFFFFFFF:
                ip_candidate = ipaddress.IPv4Address(val)
        elif host.startswith("0x"):
            try:
                val = int(host, 16)
                if 0 <= val <= 0xFFFFFFFF:
                    ip_candidate = ipaddress.IPv4Address(val)
            except ValueError:
                pass
    if ip_candidate is not None and _is_blocked_metadata_ip(ip_candidate):
        raise ValueError(f"Access to cloud metadata IP '{raw_host}' is blocked for security.")

    return cleaned


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validates every HTTP redirect Location target against SSRF rules before following."""

    def __init__(self, *, allow_http: bool = True) -> None:
        super().__init__()
        self._allow_http = allow_http

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _validate_http_url(resolved, allow_http=self._allow_http)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _open_safe_url(req: urllib.request.Request, *, timeout: float = 5.0, allow_http: bool = True) -> Any:
    """Opens a validated HTTP(S) Request with SSRF-safe redirect validation and TLS context."""
    safe_url = _validate_http_url(req.full_url, allow_http=allow_http)
    ctx = _create_ssl_context() if safe_url.lower().startswith("https://") else None
    https_handler = urllib.request.HTTPSHandler(context=ctx) if ctx is not None else urllib.request.HTTPSHandler()
    opener = urllib.request.build_opener(_SafeRedirectHandler(allow_http=allow_http), https_handler)
    return opener.open(req, timeout=timeout)


def _read_bounded_response(response: Any, max_bytes: int = MAX_HTTP_RESPONSE_BYTES) -> bytes:
    """Reads up to `max_bytes` from an HTTP response, raising ValueError if exceeded."""
    chunk = response.read(max_bytes + 1)
    if len(chunk) > max_bytes:
        raise ValueError(f"Remote HTTP response exceeded maximum allowed size of {max_bytes} bytes.")
    return chunk


def _safe_non_negative_float(val: Any, default: float = 0.0) -> float:
    """Converts a value to a finite non-negative float, preventing NaN, Inf, or negative rate injection."""
    import math

    try:
        num = float(val)
    except Exception:
        return default
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"Invalid rate value '{val}': pricing rates must be finite and non-negative (>= 0.0).")
    return num


def _resolve_region(explicit_region: str | None = None) -> str:
    """Resolves pricing region in priority order:
    1. Explicit region argument (if provided)
    2. GOOGLE_CLOUD_LOCATION environment variable (standard for Google ADK / GenAI)
    3. ADK_FINOPS_REGION environment variable
    4. Default: 'global'
    """
    val = (
        explicit_region
        or os.environ.get("GOOGLE_CLOUD_LOCATION")
        or os.environ.get("ADK_FINOPS_REGION")
        or "global"
    )
    return val.strip().lower()


def _resolve_effective_date(effective_date: Any = None) -> date:
    """Resolves effective pricing date from explicit date/datetime/ISO string, env var, or today."""
    if isinstance(effective_date, datetime):
        return effective_date.date()
    if isinstance(effective_date, date):
        return effective_date
    if isinstance(effective_date, str) and effective_date.strip():
        return date.fromisoformat(effective_date.strip()[:10])
    env_dt = os.environ.get("ADK_FINOPS_EFFECTIVE_DATE", "").strip()
    return date.fromisoformat(env_dt[:10]) if env_dt else date.today()


def _has_distinct_qualifier_suffix(suffix: str, base_key: str) -> bool:
    """Returns True if `suffix` introduces a distinct model tier/modality qualifier absent from `base_key`."""
    tokens = [t for t in re.split(r"[-_.:@/]+", suffix.lower()) if t]
    base_tokens = set(re.split(r"[-_.:@/]+", base_key.lower()))
    for tok in tokens:
        if tok in _DISTINCT_MODEL_QUALIFIERS and tok not in base_tokens:
            return True
    return False


@dataclass
class ModelRate:
    """Pricing rate card for an individual LLM model."""

    provider: str = "unknown"
    input_per_1m: float = 0.30
    output_per_1m: float = 2.50
    cached_input_per_1m: float = 0.03
    cache_creation_per_1m: float | None = None
    input_per_1m_gt_200k: float | None = None
    output_per_1m_gt_200k: float | None = None
    cached_input_per_1m_gt_200k: float | None = None
    input_per_1m_gt_128k: float | None = None
    output_per_1m_gt_128k: float | None = None
    cached_input_per_1m_gt_128k: float | None = None
    min_cacheable_tokens: int | None = None
    is_fallback: bool = False

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        region: str | None = None,
        effective_date: Any = None,
        is_fallback: bool = False,
    ) -> ModelRate:
        """Creates a ModelRate from a raw dictionary, respecting region and transition dates."""
        eff_date = _resolve_effective_date(effective_date)

        clean_region = _resolve_region(region)
        is_non_global = clean_region not in ("global", "", "default")

        effective_data = dict(data)
        # 1. Apply regional (non-global) base rates if in non-global region
        if is_non_global and isinstance(effective_data.get("non_global"), dict):
            effective_data.update(effective_data["non_global"])

        # 2. Automatically apply standard pricing starting January 1, 2027
        if "standard_pricing_2027" in data and eff_date >= date(2027, 1, 1):
            p2027 = data["standard_pricing_2027"]
            if isinstance(p2027, dict):
                effective_data.update(
                    {k: v for k, v in p2027.items() if k != "non_global"}
                )
                if is_non_global:
                    if isinstance(p2027.get("non_global"), dict):
                        effective_data.update(p2027["non_global"])
                    elif isinstance(data.get("non_global"), dict):
                        # Derive proportional regional multiplier if non_global is only at root
                        base_in = float(data.get("input_per_1m", 0.75) or 0.75)
                        ng_in = float(data["non_global"].get("input_per_1m", base_in))
                        mult = (ng_in / base_in) if base_in > 0 else 1.1
                        effective_data["input_per_1m"] = round(float(effective_data["input_per_1m"]) * mult, 6)
                        effective_data["output_per_1m"] = round(float(effective_data["output_per_1m"]) * mult, 6)
                        effective_data["cached_input_per_1m"] = round(float(effective_data["cached_input_per_1m"]) * mult, 6)

        in_gt_200k = effective_data.get("input_per_1m_gt_200k")
        out_gt_200k = effective_data.get("output_per_1m_gt_200k")
        cached_gt_200k = effective_data.get("cached_input_per_1m_gt_200k")

        in_gt_128k = effective_data.get("input_per_1m_gt_128k")
        out_gt_128k = effective_data.get("output_per_1m_gt_128k")
        cached_gt_128k = effective_data.get("cached_input_per_1m_gt_128k")

        cache_create = effective_data.get("cache_creation_per_1m", effective_data.get("cache_write_per_1m"))

        raw_min_cache = effective_data.get("min_cacheable_tokens")
        min_cache_int: int | None = None
        if raw_min_cache is not None:
            try:
                min_cache_int = max(0, int(raw_min_cache))
            except Exception:
                min_cache_int = None

        resolved_in = _safe_non_negative_float(
            effective_data.get("input_per_1m", effective_data.get("input_rate", 0.30)), 0.30
        )
        default_cached = 0.03 if is_fallback else resolved_in
        raw_cached = effective_data.get(
            "cached_input_per_1m", effective_data.get("cached_input_rate", default_cached)
        )

        return cls(
            provider=effective_data.get("provider", "unknown"),
            input_per_1m=resolved_in,
            output_per_1m=_safe_non_negative_float(
                effective_data.get("output_per_1m", effective_data.get("output_rate", 2.50)), 2.50
            ),
            cached_input_per_1m=_safe_non_negative_float(
                raw_cached if raw_cached is not None else default_cached, default_cached
            ),
            cache_creation_per_1m=_safe_non_negative_float(cache_create) if cache_create is not None else None,
            input_per_1m_gt_200k=_safe_non_negative_float(in_gt_200k) if in_gt_200k is not None else None,
            output_per_1m_gt_200k=_safe_non_negative_float(out_gt_200k) if out_gt_200k is not None else None,
            cached_input_per_1m_gt_200k=_safe_non_negative_float(cached_gt_200k) if cached_gt_200k is not None else None,
            input_per_1m_gt_128k=_safe_non_negative_float(in_gt_128k) if in_gt_128k is not None else None,
            output_per_1m_gt_128k=_safe_non_negative_float(out_gt_128k) if out_gt_128k is not None else None,
            cached_input_per_1m_gt_128k=_safe_non_negative_float(cached_gt_128k) if cached_gt_128k is not None else None,
            min_cacheable_tokens=min_cache_int,
            is_fallback=bool(effective_data.get("is_fallback", is_fallback)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serializes ModelRate to a dictionary."""
        return asdict(self)


class RateCardRegistry:
    """Thread-safe registry for model and tool pricing rate cards."""

    def __init__(
        self,
        load_defaults: bool = True,
        region: str | None = None,
        effective_date: Any = None,
        sync_remote_rates: bool | None = None,
        remote_url: str | None = None,
        remote_cache_ttl_seconds: int | None = None,
        remote_cache_path: str | Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._raw_models: dict[str, dict[str, Any]] = {}
        self._models: dict[str, ModelRate] = {}
        self._sorted_keys: list[str] = []
        self._tools: dict[str, float] = {}
        self._fallback: ModelRate = ModelRate(is_fallback=True)
        self._warned_fallback_models: set[str] = set()
        self._provider_discounts: dict[str, float] = {}  # provider -> discount multiplier (e.g. 0.85)
        self._global_discount: float = 1.0  # multiplier (1.0 = no discount)
        self._explicit_region: str | None = region.strip().lower() if region else None
        self._region: str = _resolve_region(self._explicit_region)
        self._explicit_effective_date: Any = effective_date
        self._effective_date: Any = effective_date or os.environ.get("ADK_FINOPS_EFFECTIVE_DATE")
        self._evaluated_date: date = _resolve_effective_date(self._effective_date)
        self._last_sync_status: dict[str, Any] = {"status": "bundled_default"}

        if load_defaults:
            self.load_defaults()

        # Opt-in dynamic remote rate card syncing (via parameter or ADK_FINOPS_SYNC_REMOTE_RATES=1)
        env_sync = os.environ.get("ADK_FINOPS_SYNC_REMOTE_RATES", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        env_remote_url = os.environ.get("ADK_FINOPS_REMOTE_RATE_CARD_URL", "").strip()
        should_sync = bool(sync_remote_rates) or env_sync or bool(remote_url) or bool(env_remote_url)
        if should_sync:
            self.sync_remote_rate_card(
                url=remote_url or (env_remote_url if env_remote_url else None),
                cache_path=remote_cache_path,
                cache_ttl_seconds=remote_cache_ttl_seconds,
            )

        # Check environment variable for auto-configuration
        env_path = os.environ.get("ADK_FINOPS_RATE_CARD_PATH")
        if env_path:
            try:
                if env_path.startswith(("http://", "https://")):
                    self.load_from_url(env_path)
                else:
                    self.load_from_file(env_path)
            except Exception as e:
                logger.warning(f"Failed to load rate card from ADK_FINOPS_RATE_CARD_PATH ({env_path}): {e}")

        # Check environment variable for global discount
        env_discount = os.environ.get("ADK_FINOPS_DISCOUNT_PERCENT")
        if env_discount:
            try:
                self.set_global_discount(float(env_discount))
            except ValueError:
                pass

    def _refresh_sorted_keys(self) -> None:
        """Caches model keys sorted by descending length for fast prefix resolution."""
        self._sorted_keys = sorted(self._models.keys(), key=len, reverse=True)

    def _rebuild_models(self) -> None:
        """Re-evaluates raw model dictionaries with the current region and effective_date."""
        with self._lock:
            eff_dt = self._explicit_effective_date or os.environ.get("ADK_FINOPS_EFFECTIVE_DATE")
            self._effective_date = eff_dt
            self._evaluated_date = _resolve_effective_date(eff_dt)
            for name, mdata in self._raw_models.items():
                self._models[name] = ModelRate.from_dict(
                    mdata,
                    region=self._region,
                    effective_date=self._evaluated_date,
                )
            self._refresh_sorted_keys()

    def set_region(self, region: str | None) -> None:
        """Sets the pricing region ('global' or 'non_global' / specific GCP location like 'us-central1').
        Pass None to reset to environment-variable auto-detection (GOOGLE_CLOUD_LOCATION -> ADK_FINOPS_REGION -> 'global').
        """
        with self._lock:
            self._explicit_region = region.strip().lower() if region else None
            self._region = _resolve_region(self._explicit_region)
            self._rebuild_models()

    @property
    def region(self) -> str:
        if self._explicit_region is None:
            env_reg = _resolve_region(None)
            if env_reg != self._region:
                self._region = env_reg
                self._rebuild_models()
        return self._region

    def set_effective_date(self, effective_date: Any) -> None:
        """Sets the effective date (e.g. '2026-09-21' or '2027-01-01') for date-tiered pricing."""
        with self._lock:
            self._explicit_effective_date = effective_date
            self._effective_date = effective_date
            self._rebuild_models()

    @property
    def effective_date(self) -> Any:
        return self._effective_date

    def _ensure_dynamic_env_and_date(self) -> None:
        """Refreshes cached ModelRate instances if dynamic region env vars or calendar date rolled over."""
        _ = self.region
        if self._explicit_effective_date is None:
            cur_dt = _resolve_effective_date(None)
            if cur_dt != self._evaluated_date:
                self._rebuild_models()

    def load_defaults(self) -> None:
        """Loads default bundled rate card from default_rates.json."""
        if DEFAULT_RATES_FILE.exists():
            with open(DEFAULT_RATES_FILE, encoding="utf-8") as f:
                data = json.load(f)
                self.load_from_dict(data)

    def load_from_dict(self, data: dict[str, Any]) -> None:
        """Loads or updates rate cards from a dictionary."""
        with self._lock:
            self._evaluated_date = _resolve_effective_date(self._effective_date)
            # Models
            models_data = data.get("models", {})
            for name, mdata in models_data.items():
                clean_name = name.strip().lower()
                self._raw_models[clean_name] = dict(mdata)
                self._models[clean_name] = ModelRate.from_dict(
                    mdata,
                    region=self._region,
                    effective_date=self._evaluated_date,
                )
                self._warned_fallback_models.discard(clean_name)
            self._refresh_sorted_keys()

            # Tools
            tools_data = data.get("tools", {})
            for name, fee in tools_data.items():
                self._tools[name.strip().lower()] = _safe_non_negative_float(fee, 0.0)

            # Fallback
            if "fallback" in data:
                self._fallback = ModelRate.from_dict(
                    data["fallback"],
                    region=self._region,
                    effective_date=self._evaluated_date,
                    is_fallback=True,
                )

    def load_from_file(self, file_path: str | Path) -> None:
        """Loads rate cards from a JSON file path."""
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"Rate card file not found: {file_path}")

        with open(p, encoding="utf-8") as f:
            data = json.load(f)
            self.load_from_dict(data)
            logger.info(f"Loaded custom rate card from {file_path}")

    def load_from_url(self, url: str, timeout_seconds: float = 5.0) -> dict[str, Any]:
        """Fetches and loads rate cards from a remote HTTP/HTTPS URL."""
        safe_url = _validate_http_url(url, allow_http=True)
        req = urllib.request.Request(
            safe_url,
            headers={"User-Agent": f"adk-finops/{__version__}"},
        )
        with _open_safe_url(req, timeout=timeout_seconds, allow_http=True) as response:
            content = _read_bounded_response(response).decode("utf-8")
            data = json.loads(content)
            self.load_from_dict(data)
            logger.info(f"Loaded custom rate card from URL: {safe_url}")
            return data

    def sync_remote_rate_card(
        self,
        url: str | None = None,
        cache_path: str | Path | None = None,
        cache_ttl_seconds: int | None = None,
        force: bool = False,
        timeout_seconds: float = 4.0,
        background: bool = False,
    ) -> dict[str, Any]:
        """Dynamically syncs the rate card from a remote JSON endpoint with local disk caching (24h TTL) and offline fallback.

        Args:
            url: Remote JSON URL (defaults to ADK_FINOPS_REMOTE_RATE_CARD_URL or canonical GitHub raw default_rates.json).
            cache_path: Local disk cache path (defaults to ~/.cache/adk-finops/remote_rates.json).
            cache_ttl_seconds: Cache freshness TTL in seconds (defaults to 86400s / 24h).
            force: If True, bypasses the local cache TTL and fetches fresh rates from the remote URL.
            timeout_seconds: HTTP request timeout in seconds.
            background: If True, performs the remote sync asynchronously in a daemon thread.

        Returns:
            Status dictionary describing whether rates were loaded from 'cached', 'synced', 'stale_cache_fallback', or 'bundled_fallback'.
        """
        target_url = (
            url
            or os.environ.get("ADK_FINOPS_REMOTE_RATE_CARD_URL", "").strip()
            or DEFAULT_REMOTE_RATE_CARD_URL
        )
        target_cache = Path(
            cache_path
            or os.environ.get("ADK_FINOPS_REMOTE_CACHE_PATH", "").strip()
            or DEFAULT_REMOTE_CACHE_PATH
        )
        ttl = (
            cache_ttl_seconds
            if cache_ttl_seconds is not None
            else int(os.environ.get("ADK_FINOPS_REMOTE_CACHE_TTL", str(DEFAULT_REMOTE_CACHE_TTL_SECONDS)))
        )

        def _do_sync() -> dict[str, Any]:
            now = time.time()
            # 1. Check fresh local cache if not forced
            if not force and target_cache.exists():
                try:
                    with open(target_cache, encoding="utf-8") as f:
                        cached_data = json.load(f)
                    meta = cached_data.get("_sync_metadata", {})
                    cached_source_url = meta.get("source_url")
                    fetched_at = float(meta.get("fetched_at_epoch") or target_cache.stat().st_mtime)
                    age = now - fetched_at
                    if (
                        age < ttl
                        and isinstance(cached_data.get("models"), dict)
                        and (not cached_source_url or cached_source_url == target_url)
                    ):
                        self.load_from_dict(cached_data)
                        status = {
                            "status": "cached",
                            "source": str(target_cache),
                            "url": target_url,
                            "models_loaded": len(cached_data.get("models", {})),
                            "tools_loaded": len(cached_data.get("tools", {})),
                            "age_seconds": round(age, 1),
                            "ttl_seconds": ttl,
                        }
                        self._last_sync_status = status
                        logger.info(
                            f"[FinOps Rate Card] Loaded {status['models_loaded']} models from fresh local cache ({target_cache}, age={status['age_seconds']}s)"
                        )
                        return status
                except Exception as e:
                    logger.debug(f"[FinOps Rate Card] Could not read cache file {target_cache}: {e}")

            # 2. Fetch from remote URL
            try:
                data = self.load_from_url(target_url, timeout_seconds=timeout_seconds)
                if not isinstance(data.get("models"), dict):
                    raise ValueError(f"Remote rate card at {target_url} missing 'models' dictionary")

                # Save to local disk cache with sync metadata
                try:
                    target_cache.parent.mkdir(parents=True, exist_ok=True)
                    to_cache = dict(data)
                    to_cache["_sync_metadata"] = {
                        "fetched_at_epoch": now,
                        "fetched_at_iso": datetime.now(timezone.utc).isoformat(),
                        "source_url": target_url,
                        "adk_finops_version": __version__,
                    }
                    with open(target_cache, "w", encoding="utf-8") as f:
                        json.dump(to_cache, f, indent=2)
                except Exception as cache_err:
                    logger.debug(f"[FinOps Rate Card] Could not write cache to {target_cache}: {cache_err}")

                status = {
                    "status": "synced",
                    "source": target_url,
                    "cache_path": str(target_cache),
                    "models_loaded": len(data.get("models", {})),
                    "tools_loaded": len(data.get("tools", {})),
                }
                self._last_sync_status = status
                logger.info(
                    f"[FinOps Rate Card] Synced {status['models_loaded']} models from remote rate card ({target_url})"
                )
                return status
            except Exception as net_err:
                # 3. Graceful fallback to stale cache if available, else bundled default_rates.json
                if target_cache.exists():
                    try:
                        with open(target_cache, encoding="utf-8") as f:
                            stale_data = json.load(f)
                        if isinstance(stale_data.get("models"), dict):
                            self.load_from_dict(stale_data)
                            status = {
                                "status": "stale_cache_fallback",
                                "source": str(target_cache),
                                "url": target_url,
                                "models_loaded": len(stale_data.get("models", {})),
                                "error": str(net_err),
                            }
                            self._last_sync_status = status
                            logger.warning(
                                f"[FinOps Rate Card] Remote sync failed ({net_err}); using cached rate card at {target_cache}"
                            )
                            return status
                    except Exception:
                        pass

                status = {
                    "status": "bundled_fallback",
                    "source": str(DEFAULT_RATES_FILE),
                    "url": target_url,
                    "models_loaded": len(self._models),
                    "error": str(net_err),
                }
                self._last_sync_status = status
                logger.warning(
                    f"[FinOps Rate Card] Remote sync failed ({net_err}); falling back to bundled default_rates.json"
                )
                return status

        if background:
            t = threading.Thread(target=_do_sync, daemon=True, name="adk-finops-rate-sync")
            t.start()
            return {
                "status": "scheduled_background",
                "url": target_url,
                "cache_path": str(target_cache),
            }

        return _do_sync()

    @property
    def last_sync_status(self) -> dict[str, Any]:
        return dict(self._last_sync_status)

    def register_model(self, model_name: str, rate: ModelRate | dict[str, Any]) -> None:
        """Registers or overrides a single model rate card."""
        with self._lock:
            clean = model_name.strip().lower()
            if isinstance(rate, dict):
                self._raw_models[clean] = dict(rate)
                rate = ModelRate.from_dict(
                    rate,
                    region=self._region,
                    effective_date=self._evaluated_date,
                )
            else:
                self._raw_models[clean] = rate.to_dict()
            self._models[clean] = rate
            self._refresh_sorted_keys()
            self._warned_fallback_models.discard(clean)

    def register_tool(self, tool_name: str, cost_per_call_usd: float) -> None:
        """Registers or overrides a fixed fee per tool call."""
        with self._lock:
            self._tools[tool_name.strip().lower()] = _safe_non_negative_float(cost_per_call_usd, 0.0)

    def set_global_discount(self, discount_percent: float) -> None:
        """Sets a global discount percentage applied to all models and tools.

        Example:
            registry.set_global_discount(15.0)  # 15% discount -> multiplier 0.85
        """
        pct = float(discount_percent)
        if not math.isfinite(pct):
            raise ValueError(f"Invalid discount_percent '{discount_percent}': must be a finite number.")
        pct = min(100.0, max(0.0, pct))
        with self._lock:
            self._global_discount = max(0.0, 1.0 - (pct / 100.0))
            logger.info(f"Set global discount: {pct}% (multiplier={self._global_discount:.4f})")

    def set_provider_discount(self, provider: str, discount_percent: float) -> None:
        """Sets an enterprise discount percentage for a specific provider (e.g. 'google').

        Example:
            registry.set_provider_discount('google', 20.0)  # 20% discount on all Google models
        """
        pct = float(discount_percent)
        if not math.isfinite(pct):
            raise ValueError(f"Invalid discount_percent '{discount_percent}': must be a finite number.")
        pct = min(100.0, max(0.0, pct))
        with self._lock:
            mult = max(0.0, 1.0 - (pct / 100.0))
            self._provider_discounts[provider.strip().lower()] = mult
            logger.info(f"Set provider '{provider}' discount: {pct}% (multiplier={mult:.4f})")

    def _resolve_for_region_override(self, key: str, embedded_region: str | None) -> ModelRate:
        """Returns cached ModelRate, or evaluates raw model dict against an embedded resource-path region."""
        if embedded_region and key in self._raw_models:
            raw = self._raw_models[key]
            if "non_global" in raw or "standard_pricing_2027" in raw:
                return ModelRate.from_dict(
                    raw,
                    region=embedded_region,
                    effective_date=self._evaluated_date,
                )
        return self._models[key]

    def resolve_model(self, model_name: str | None, *, warn_on_fallback: bool = True) -> ModelRate:
        """Resolves the best matching ModelRate for a model identifier."""
        if not model_name:
            return self._fallback

        clean = model_name.strip().lower()
        # Handle comma-joined multi-model display strings (e.g. "gemini-2.5-pro, gemini-2.5-flash")
        if "," in clean:
            clean = clean.split(",", 1)[0].strip()
            if not clean:
                return self._fallback

        embedded_region: str | None = None
        if "/locations/" in clean and self._explicit_region is None and not (
            os.environ.get("GOOGLE_CLOUD_LOCATION") or os.environ.get("ADK_FINOPS_REGION")
        ):
            loc_match = _VERTEX_LOCATION_RE.search(clean)
            if loc_match:
                embedded_region = loc_match.group(1).lower()

        bare = clean.rsplit("/", 1)[-1] if "/" in clean else clean

        with self._lock:
            self._ensure_dynamic_env_and_date()

            # 1. If prefixed (e.g. 'vertex_ai/gemini-3.7-flash') and bare entry carries curated
            #    regional / 2027 rules missing from the prefixed entry, prefer the curated bare entry.
            if "/" in clean and bare in self._raw_models:
                bare_raw = self._raw_models[bare]
                clean_raw = self._raw_models.get(clean, {})
                if (
                    ("non_global" in bare_raw or "standard_pricing_2027" in bare_raw)
                    and "non_global" not in clean_raw
                    and "standard_pricing_2027" not in clean_raw
                ):
                    return self._resolve_for_region_override(bare, embedded_region)

            # 2. Exact match on full key
            if clean in self._models:
                return self._resolve_for_region_override(clean, embedded_region)

            # 3. Exact match on bare model name after stripping provider/resource prefix
            if bare != clean and bare in self._models:
                return self._resolve_for_region_override(bare, embedded_region)

            # 4. Exact match under canonical provider prefixes (e.g. bare 'gemini-2.0-flash-lite' -> 'gemini/gemini-2.0-flash-lite')
            for prov_prefix in ("gemini/", "vertex_ai/", "openai/", "anthropic/", "deepseek/", "mistral/", "cohere/"):
                cand = f"{prov_prefix}{bare}"
                if cand in self._models:
                    return self._resolve_for_region_override(cand, embedded_region)

            # 5. Boundary-aware longest prefix match (e.g. 'gemini-2.5-pro-001' -> 'gemini-2.5-pro')
            candidates_to_test = [clean] if bare == clean else [clean, bare]
            for target in candidates_to_test:
                for key in self._sorted_keys:
                    if target.startswith(key):
                        rem = target[len(key):]
                        if not rem:
                            return self._resolve_for_region_override(key, embedded_region)
                        if rem[0] in "-_.:@" and not _has_distinct_qualifier_suffix(rem, key):
                            return self._resolve_for_region_override(key, embedded_region)
                    elif len(key) >= 4 and "/" not in key:
                        # Match after provider dot-prefix (e.g. 'anthropic.claude-3-5-sonnet-20241022-v2:0')
                        idx = target.find(f".{key}")
                        if idx != -1:
                            rem = target[idx + 1 + len(key):]
                            if not rem or (rem[0] in "-_.:@" and not _has_distinct_qualifier_suffix(rem, key)):
                                return self._resolve_for_region_override(key, embedded_region)

            # 6. Unrecognized model -> warn once (unless suppressed) and return fallback rate card
            if warn_on_fallback and clean not in self._warned_fallback_models:
                self._warned_fallback_models.add(clean)
                warn_msg = (
                    f"Model '{model_name}' is not in the default rate card; applying fallback pricing "
                    f"(input=${self._fallback.input_per_1m}/1M, output=${self._fallback.output_per_1m}/1M, "
                    f"cached=${self._fallback.cached_input_per_1m}/1M). "
                    f"Please register exact rates for this model via: "
                    f"CostTracker.register_rate_card('{model_name}', "
                    f"{{'provider': '...', 'input_per_1m': ..., 'output_per_1m': ..., 'cached_input_per_1m': ...}})"
                )
                logger.warning(warn_msg)
                print(f"⚠️ [FinOps Rate Card] {warn_msg}", flush=True)

            return self._fallback

    def get_effective_discount(self, provider: str) -> float:
        """Calculates effective multiplier after combining global and provider discounts."""
        with self._lock:
            provider_mult = self._provider_discounts.get((provider or "").strip().lower(), 1.0)
            return self._global_discount * provider_mult

    def get_tool_fee(self, tool_name: str, provider: str | None = None) -> float:
        """Retrieves fee for a tool after applying global and optional provider discounts."""
        clean = tool_name.strip().lower()
        eff_provider = (provider or "").strip().lower()
        if not eff_provider and clean in _GOOGLE_GROUNDING_TOOLS:
            eff_provider = "google"
        with self._lock:
            base_fee = self._tools.get(clean, 0.0)
            mult = self.get_effective_discount(eff_provider) if eff_provider else self._global_discount
            return round(base_fee * mult, 7)

    def get_rate(self, model_name: str | None) -> ModelRate:
        """Alias for `resolve_model(model_name)`."""
        return self.resolve_model(model_name)

    def all_rates(self) -> dict[str, ModelRate]:
        """Returns a shallow copy of all registered `{model_name: ModelRate}` mappings."""
        with self._lock:
            return dict(self._models)

    @property
    def registered_models(self) -> list[str]:
        with self._lock:
            return list(self._models.keys())

    @property
    def registered_tools(self) -> list[str]:
        with self._lock:
            return list(self._tools.keys())


