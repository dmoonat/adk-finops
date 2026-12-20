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

"""Universal LLM Token Usage & FinOps Cost Tracking Engine.

Zero external dependencies (pure Python standard library).
Thread-safe, async-safe, multi-provider, with decoupled rate cards,
context caching, thinking tokens billing, and dual turn/session tracking.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import math
import os
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any, ClassVar

from .rate_card import ModelRate, RateCardRegistry

logger = logging.getLogger("adk_finops.tracker")


class _TrackedLLMCall:
    """Context manager helper for measuring standalone LLM call latency, TTFT, and token throughput."""

    def __init__(
        self,
        tracker_cls: Any,
        run_id: str | None = None,
        model_name: str = "gemini-2.5-flash",
        session_id: str | None = None,
        agent_name: str | None = None,
        task_name: str | None = None,
    ) -> None:
        self._tracker_cls = tracker_cls
        self.run_id = run_id
        self.model_name = model_name
        self.session_id = session_id
        self.agent_name = agent_name
        self.task_name = task_name
        self._start_ns: int = time.perf_counter_ns()
        self._first_token_ns: int | None = None
        self.ttft_ms: float | None = None
        self.latency_ms: float = 0.0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.cached_tokens: int = 0
        self.cache_creation_tokens: int = 0
        self.thoughts_tokens: int = 0
        self._usage_set: bool = False
        self.record: dict[str, Any] = {}

    def mark_first_token(self) -> float:
        """Marks the arrival of the first streamed token and returns TTFT in milliseconds."""
        if self._first_token_ns is None:
            self._first_token_ns = time.perf_counter_ns()
            self.ttft_ms = round(max(0.0, (self._first_token_ns - self._start_ns) / 1_000_000.0), 2)
        return self.ttft_ms or 0.0

    def set_usage(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        thoughts_tokens: int = 0,
        model_name: str | None = None,
        cache_creation_tokens: int = 0,
    ) -> None:
        """Explicitly sets token counts for this LLM call."""
        self.prompt_tokens = max(0, int(prompt_tokens or 0))
        self.completion_tokens = max(0, int(completion_tokens or 0))
        self.cached_tokens = max(0, int(cached_tokens or 0))
        self.cache_creation_tokens = max(0, int(cache_creation_tokens or 0))
        self.thoughts_tokens = max(0, int(thoughts_tokens or 0))
        if model_name:
            self.model_name = model_name
        self._usage_set = True

    # Alias matching README standalone examples (`call.record_usage(...)`)
    record_usage = set_usage

    def __enter__(self) -> _TrackedLLMCall:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self._finalize()
        return False

    async def __aenter__(self) -> _TrackedLLMCall:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self._finalize()
        return False

    def set_response(self, response: Any) -> None:
        """Extracts token usage metadata from a Gemini, OpenAI, Anthropic, or dict response."""
        if response is None:
            return
        if getattr(response, "partial", None) is True and self._first_token_ns is None:
            self.mark_first_token()

        model_ver = (
            getattr(response, "model_version", None)
            or getattr(response, "model", None)
            or (response.get("model_version") or response.get("model") if isinstance(response, dict) else None)
        )
        if isinstance(model_ver, str) and model_ver.strip():
            self.model_name = model_ver.strip()

        usage = getattr(response, "usage_metadata", None) or getattr(response, "usage", None)
        if usage is None and isinstance(response, dict):
            nested = response.get("usage_metadata") or response.get("usage")
            if nested is not None:
                usage = nested
            elif any(
                k in response
                for k in (
                    "prompt_token_count",
                    "prompt_tokens",
                    "input_tokens",
                    "candidates_token_count",
                    "completion_tokens",
                    "output_tokens",
                )
            ):
                usage = response

        if usage is None:
            return

        def _get_val(obj: Any, *keys: str) -> int | None:
            for k in keys:
                val = obj.get(k) if isinstance(obj, dict) else getattr(obj, k, None)
                if val is not None:
                    try:
                        return max(0, int(val))
                    except (TypeError, ValueError):
                        pass
            return None

        def _get_sub(obj: Any, *keys: str) -> Any:
            for k in keys:
                sub = obj.get(k) if isinstance(obj, dict) else getattr(obj, k, None)
                if sub is not None:
                    return sub
            return None

        has_gemini_prompt = _get_val(usage, "prompt_token_count") is not None
        has_openai_prompt = _get_val(usage, "prompt_tokens") is not None
        has_anthropic_input = _get_val(usage, "input_tokens") is not None
        has_gemini_cand = _get_val(usage, "candidates_token_count") is not None
        has_gemini_thoughts = _get_val(usage, "thoughts_token_count", "thoughts_tokens") is not None

        if not (
            has_gemini_prompt
            or has_openai_prompt
            or has_anthropic_input
            or has_gemini_cand
            or _get_val(usage, "completion_tokens", "output_tokens") is not None
        ):
            return

        prompt_details = _get_sub(usage, "prompt_tokens_details", "input_tokens_details")
        comp_details = _get_sub(usage, "completion_tokens_details", "output_tokens_details")

        p_tok = _get_val(usage, "prompt_token_count", "prompt_tokens", "input_tokens") or 0
        c_tok = _get_val(usage, "candidates_token_count", "completion_tokens", "output_tokens") or 0

        nested_reasoning = _get_val(comp_details, "reasoning_tokens") if comp_details is not None else None
        th_tok = (
            _get_val(usage, "thoughts_token_count", "thoughts_tokens", "reasoning_tokens")
            if _get_val(usage, "thoughts_token_count", "thoughts_tokens", "reasoning_tokens") is not None
            else (nested_reasoning or 0)
        )

        nested_cached = _get_val(prompt_details, "cached_tokens") if prompt_details is not None else None
        ca_tok = (
            _get_val(usage, "cached_content_token_count", "cached_tokens", "cache_read_input_tokens")
            if _get_val(usage, "cached_content_token_count", "cached_tokens", "cache_read_input_tokens") is not None
            else (nested_cached or 0)
        )
        cache_create_tok = _get_val(usage, "cache_creation_input_tokens") or 0

        # Normalize Anthropic input_tokens (which reports ONLY uncached input tokens, excluding
        # cache_read_input_tokens and cache_creation_input_tokens) into total prompt_tokens.
        is_anthropic_style = (
            not has_gemini_prompt
            and not has_openai_prompt
            and has_anthropic_input
            and (
                _get_val(usage, "cache_read_input_tokens") is not None
                or _get_val(usage, "cache_creation_input_tokens") is not None
                or "claude" in (self.model_name or "").lower()
            )
        )
        if is_anthropic_style:
            p_tok = p_tok + ca_tok + cache_create_tok

        # Normalize OpenAI completion_tokens / output_tokens, which ALREADY include reasoning_tokens
        # (unlike Gemini's candidates_token_count which excludes thoughts_token_count).
        if not has_gemini_cand and not has_gemini_thoughts and th_tok > 0 and c_tok >= th_tok:
            c_tok = c_tok - th_tok

        self.prompt_tokens = p_tok
        self.completion_tokens = c_tok
        self.thoughts_tokens = th_tok
        self.cached_tokens = ca_tok
        self.cache_creation_tokens = cache_create_tok
        self._usage_set = True

    def _finalize(self) -> dict[str, Any]:
        self.latency_ms = round(max(0.0, (time.perf_counter_ns() - self._start_ns) / 1_000_000.0), 2)
        if self._usage_set:
            self.record = self._tracker_cls.record_usage(
                run_id=self.run_id,
                session_id=self.session_id,
                model_name=self.model_name,
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                cached_tokens=self.cached_tokens,
                cache_creation_tokens=self.cache_creation_tokens,
                thoughts_tokens=self.thoughts_tokens,
                latency_ms=self.latency_ms,
                ttft_ms=self.ttft_ms,
                task_name=self.task_name,
                agent_name=self.agent_name,
            )
        return self.record


class _TrackedToolCall:
    """Context manager helper for measuring standalone tool execution latency and fee."""

    def __init__(
        self,
        tracker_cls: Any,
        run_id: str | None,
        tool_name: str,
        count: int = 1,
        task_name: str | None = None,
        custom_cost_usd: float | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        provider: str | None = None,
    ) -> None:
        self._tracker_cls = tracker_cls
        self.run_id = run_id
        self.tool_name = tool_name
        self.count = count
        self.task_name = task_name
        self.custom_cost_usd = custom_cost_usd
        self.session_id = session_id
        self.agent_name = agent_name
        self.provider = provider
        self._start_ns: int = time.perf_counter_ns()
        self.latency_ms: float = 0.0
        self.cost_usd: float = 0.0

    def set_custom_cost(self, custom_cost_usd: float) -> None:
        """Overrides the custom USD fee for this tool invocation."""
        self.custom_cost_usd = float(custom_cost_usd)

    def __enter__(self) -> _TrackedToolCall:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self._finalize()
        return False

    async def __aenter__(self) -> _TrackedToolCall:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self._finalize()
        return False

    def _finalize(self) -> float:
        self.latency_ms = round(max(0.0, (time.perf_counter_ns() - self._start_ns) / 1_000_000.0), 2)
        self.cost_usd = self._tracker_cls.record_tool_call(
            run_id=self.run_id,
            session_id=self.session_id,
            tool_name=self.tool_name,
            count=self.count,
            task_name=self.task_name,
            custom_cost_usd=self.custom_cost_usd,
            agent_name=self.agent_name,
            provider=self.provider,
            latency_ms=self.latency_ms,
        )
        return self.cost_usd


class BudgetExceededError(Exception):
    """Raised when an agent turn or session exceeds its configured USD budget limit."""

    def __init__(
        self,
        message: str,
        current_cost_usd: float,
        budget_limit_usd: float,
        scope: str = "session",
        session_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.current_cost_usd = current_cost_usd
        self.budget_limit_usd = budget_limit_usd
        self.scope = scope
        self.session_id = session_id


class CostTracker:
    """Universal LLM & Tool Cost Tracking Engine with Budget Guardrails."""

    MAX_ACTIVE_SESSIONS: ClassVar[int] = 5_000
    MAX_TASK_HISTORY: ClassVar[int] = 10_000

    _lock: ClassVar[threading.RLock] = threading.RLock()
    _active_runs: ClassVar[dict[str, dict[str, Any]]] = {}
    _registry: ClassVar[RateCardRegistry] = RateCardRegistry()
    _enabled: ClassVar[bool] = True
    _budgets: ClassVar[dict[str, dict[str, float]]] = {}
    _global_budget: ClassVar[dict[str, float]] = {}
    _task_history: ClassVar[list[dict[str, Any]]] = []
    _agent_hierarchy: ClassVar[dict[str, dict[str, str | None]]] = {}
    _optimization_advisor_enabled: ClassVar[bool] = True

    @classmethod
    def set_optimization_advisor_enabled(cls, enabled: bool) -> None:
        """Enables or disables the Automated FinOps Optimization Advisor."""
        with cls._lock:
            cls._optimization_advisor_enabled = bool(enabled)

    @classmethod
    def is_optimization_advisor_enabled(cls) -> bool:
        """Returns whether the Automated FinOps Optimization Advisor is enabled."""
        return cls._optimization_advisor_enabled

    @classmethod
    def register_agent_hierarchy(
        cls,
        agent_name: str,
        parent_agent_name: str | None = None,
        root_agent_name: str | None = None,
    ) -> None:
        """Registers the parent and root agent relationship for a given agent."""
        if not agent_name:
            return
        with cls._lock:
            eff_root = root_agent_name or parent_agent_name or agent_name
            eff_parent = parent_agent_name if parent_agent_name != agent_name else None
            cls._agent_hierarchy[agent_name] = {
                "parent_agent_name": eff_parent,
                "root_agent_name": eff_root,
            }

    @classmethod
    def get_agent_hierarchy(
        cls,
        agent_name: str | None,
        session_id: str | None = None,
    ) -> tuple[str | None, str | None]:
        """Returns (parent_agent_name, root_agent_name) for an agent within a session."""
        with cls._lock:
            sess_root = None
            if session_id and session_id in cls._active_runs:
                sess_root = cls._active_runs[session_id].get("root_agent_name")
            if agent_name and agent_name in cls._agent_hierarchy:
                info = cls._agent_hierarchy[agent_name]
                # Prefer the active session's explicit root_agent_name over global defaults
                # so shared sub-agent names across distinct workflows don't cross-contaminate.
                reg_root = info.get("root_agent_name")
                root = sess_root or reg_root or agent_name
                parent = info.get("parent_agent_name")
                if sess_root and reg_root and sess_root != reg_root and parent == reg_root:
                    parent = sess_root
                if parent is None and root and agent_name != root:
                    parent = root
                return parent, root
            if agent_name:
                root = sess_root or agent_name
                parent = root if agent_name != root else None
                return parent, root
            return None, sess_root

    @classmethod
    def get_registry(cls) -> RateCardRegistry:
        """Returns the active RateCardRegistry instance."""
        return cls._registry

    @classmethod
    def set_registry(cls, registry: RateCardRegistry) -> None:
        """Replaces the active RateCardRegistry instance."""
        with cls._lock:
            cls._registry = registry

    @classmethod
    def set_region(cls, region: str) -> None:
        """Sets the pricing region ('global' or 'non_global' / specific GCP region like 'us-central1')."""
        with cls._lock:
            cls._registry.set_region(region)

    @classmethod
    def set_effective_date(cls, effective_date: Any) -> None:
        """Sets the effective date (e.g. '2026-09-21' or '2027-01-01') for date-tiered pricing."""
        with cls._lock:
            cls._registry.set_effective_date(effective_date)

    @classmethod
    def is_enabled(cls) -> bool:
        """Checks if cost tracking is globally active."""
        return cls._enabled

    @classmethod
    def set_enabled(cls, enabled: bool) -> None:
        """Dynamically enable or disable cost tracking system-wide."""
        cls._enabled = bool(enabled)
        logger.info(f"CostTracker active status changed: enabled={cls._enabled}")

    @classmethod
    def load_rate_card_file(cls, file_path: str) -> None:
        """Loads rate cards from a JSON file into the registry."""
        cls._registry.load_from_file(file_path)

    @classmethod
    def load_rate_card_url(cls, url: str) -> None:
        """Loads rate cards from a remote URL into the registry."""
        cls._registry.load_from_url(url)

    @classmethod
    def sync_remote_rate_card(
        cls,
        url: str | None = None,
        cache_path: str | None = None,
        cache_ttl_seconds: int | None = None,
        force: bool = False,
        timeout_seconds: float = 4.0,
        background: bool = False,
    ) -> dict[str, Any]:
        """Dynamically syncs the rate card from a remote JSON endpoint with local disk caching (24h TTL) and offline fallback."""
        return cls._registry.sync_remote_rate_card(
            url=url,
            cache_path=cache_path,
            cache_ttl_seconds=cache_ttl_seconds,
            force=force,
            timeout_seconds=timeout_seconds,
            background=background,
        )

    @classmethod
    def register_rate_card(cls, model_name: str, rate_card: dict[str, Any] | ModelRate) -> None:
        """Registers or overrides a pricing rate card for a model."""
        cls._registry.register_model(model_name, rate_card)

    @classmethod
    def register_tool_rate(cls, tool_name: str, cost_per_call_usd: float) -> None:
        """Registers a fixed fee per invocation for a specific tool or grounding service."""
        cls._registry.register_tool(tool_name, cost_per_call_usd)

    @classmethod
    def register_token_profile(
        cls,
        provider_or_model: str,
        profile: dict[str, Any],
        *,
        merge: bool = True,
        base_provider: str = "google",
    ) -> dict[str, Any]:
        """Registers a new provider/model token profile or updates an existing one for pre-flight estimation."""
        from .token_profiles import TokenProfileRegistry

        return TokenProfileRegistry.register(
            provider_or_model, profile, merge=merge, base_provider=base_provider
        )

    @classmethod
    def update_token_profile(
        cls, provider_or_model: str, updates: dict[str, Any]
    ) -> dict[str, Any]:
        """Updates specific keys in an existing provider/model token profile."""
        from .token_profiles import TokenProfileRegistry

        return TokenProfileRegistry.update(provider_or_model, updates)

    @classmethod
    def get_token_profile(
        cls, provider_or_model: str, default_provider: str = "google"
    ) -> dict[str, Any]:
        """Retrieves a provider/model token profile."""
        from .token_profiles import TokenProfileRegistry

        return TokenProfileRegistry.get(provider_or_model, default_provider=default_provider)

    @classmethod
    def load_token_profiles_file(cls, file_path: str | Path, *, merge: bool = True) -> None:
        """Loads provider/model token profiles from a local JSON file."""
        from .token_profiles import TokenProfileRegistry

        TokenProfileRegistry.load_from_file(file_path, merge=merge)

    @classmethod
    def reset_token_profiles(cls) -> None:
        """Resets all provider token profiles back to built-in defaults."""
        from .token_profiles import TokenProfileRegistry

        TokenProfileRegistry.reset()

    @classmethod
    def set_discount(cls, discount_percent: float, provider: str | None = None) -> None:
        """Sets enterprise discount percentage (globally or for a specific provider)."""
        if provider:
            cls._registry.set_provider_discount(provider, discount_percent)
        else:
            cls._registry.set_global_discount(discount_percent)

    @classmethod
    def reset(cls) -> None:
        """Clears all active runs, budgets, and resets global state."""
        with cls._lock:
            cls._active_runs.clear()
            cls._budgets.clear()
            cls._global_budget.clear()
            cls._task_history.clear()
            cls._agent_hierarchy.clear()
            cls._enabled = True
            cls._optimization_advisor_enabled = True

    @classmethod
    def reset_budgets(cls) -> None:
        """Clears all configured session, turn, and agent budgets."""
        with cls._lock:
            cls._budgets.clear()
            cls._global_budget.clear()

    @classmethod
    def set_budget(
        cls,
        session_id: str | None = None,
        session_limit_usd: float | None = None,
        turn_limit_usd: float | None = None,
        agent_limits_usd: dict[str, float] | None = None,
        session_budget_usd: float | None = None,
        turn_budget_usd: float | None = None,
        agent_budgets: dict[str, float] | None = None,
        max_prompt_tokens: int | None = None,
    ) -> None:
        """Configures budget limits in USD and optional max_prompt_tokens globally or for a specific session/agent."""
        eff_session_limit = session_limit_usd if session_limit_usd is not None else session_budget_usd
        eff_turn_limit = turn_limit_usd if turn_limit_usd is not None else turn_budget_usd
        eff_agent_limits = agent_limits_usd if agent_limits_usd is not None else agent_budgets

        with cls._lock:
            if session_id and session_id not in cls._budgets and len(cls._budgets) >= cls.MAX_ACTIVE_SESSIONS:
                oldest_key = next(iter(cls._budgets))
                cls._budgets.pop(oldest_key, None)
            target = cls._budgets.setdefault(session_id, {}) if session_id else cls._global_budget
            if eff_session_limit is not None:
                target["session"] = float(eff_session_limit)
            if eff_turn_limit is not None:
                target["turn"] = float(eff_turn_limit)
            if eff_agent_limits is not None:
                current_agents = target.setdefault("agents", {})
                for a_name, a_limit in eff_agent_limits.items():
                    current_agents[a_name] = float(a_limit)
            if max_prompt_tokens is not None:
                target["max_prompt_tokens"] = int(max_prompt_tokens)

    @classmethod
    def get_budget(cls, session_id: str | None = None) -> dict[str, Any]:
        """Retrieves configured budget limits for a session or global defaults."""
        with cls._lock:
            sess_budget = cls._budgets.get(session_id, {}) if session_id else {}
            global_agents = cls._global_budget.get("agents", {})
            sess_agents = sess_budget.get("agents", {})
            merged_agents = {**global_agents, **sess_agents}
            return {
                "session": sess_budget.get("session", cls._global_budget.get("session")),
                "turn": sess_budget.get("turn", cls._global_budget.get("turn")),
                "agents": merged_agents,
                "max_prompt_tokens": sess_budget.get(
                    "max_prompt_tokens", cls._global_budget.get("max_prompt_tokens")
                ),
            }

    @classmethod
    def check_budget(
        cls,
        run_id: str | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
    ) -> tuple[bool, str | None, dict[str, Any]]:
        """Checks if either turn, session, or specific agent has exceeded its configured budget.

        Returns: (is_exceeded, reason_str, budget_status_dict)
        """
        budget_info = cls.get_budget(session_id)
        session_limit = budget_info.get("session")
        turn_limit = budget_info.get("turn")
        agent_limits: dict[str, float] = budget_info.get("agents", {})

        with cls._lock:
            sess_cost = 0.0
            agent_cost = 0.0
            if session_id and session_id in cls._active_runs:
                sess_run = cls._active_runs[session_id]
                sess_cost = sess_run.get("total_cost_usd", 0.0)
                if agent_name and "breakdown_by_agent" in sess_run:
                    agent_cost = sess_run["breakdown_by_agent"].get(agent_name, {}).get("total_cost_usd", 0.0)

            turn_cost = 0.0
            if run_id and run_id in cls._active_runs:
                turn_run = cls._active_runs[run_id]
                turn_cost = turn_run.get("total_cost_usd", 0.0)
                if agent_name and not agent_cost and "breakdown_by_agent" in turn_run:
                    agent_cost = turn_run["breakdown_by_agent"].get(agent_name, {}).get("total_cost_usd", 0.0)

        # Check agent limit first if agent_name has a specific limit configured
        if agent_name and agent_name in agent_limits:
            agent_limit = agent_limits[agent_name]
            if agent_cost >= agent_limit:
                reason = f"Agent '{agent_name}' budget limit of ${agent_limit:.4f} exceeded (current: ${agent_cost:.4f})"
                status = {
                    "exceeded": True,
                    "scope": "agent",
                    "agent_name": agent_name,
                    "current_cost_usd": agent_cost,
                    "budget_limit_usd": agent_limit,
                    "utilization_pct": round((agent_cost / agent_limit) * 100, 1) if agent_limit > 0 else 100.0,
                }
                return True, reason, status

        # Check session limit
        if session_limit is not None and sess_cost >= session_limit:
            reason = f"Session budget limit of ${session_limit:.4f} exceeded (current: ${sess_cost:.4f})"
            status = {
                "exceeded": True,
                "scope": "session",
                "current_cost_usd": sess_cost,
                "budget_limit_usd": session_limit,
                "utilization_pct": round((sess_cost / session_limit) * 100, 1) if session_limit > 0 else 100.0,
            }
            return True, reason, status

        # Check turn limit
        if turn_limit is not None and turn_cost >= turn_limit:
            reason = f"Turn budget limit of ${turn_limit:.4f} exceeded (current: ${turn_cost:.4f})"
            status = {
                "exceeded": True,
                "scope": "turn",
                "current_cost_usd": turn_cost,
                "budget_limit_usd": turn_limit,
                "utilization_pct": round((turn_cost / turn_limit) * 100, 1) if turn_limit > 0 else 100.0,
            }
            return True, reason, status

        # Under budget
        utilization = 0.0
        eff_limit: float | None = session_limit if session_limit is not None else turn_limit
        eff_curr_cost: float = sess_cost if (session_limit is not None or run_id is None) else turn_cost
        if agent_name and agent_name in agent_limits and agent_limits[agent_name] > 0:
            utilization = round((agent_cost / agent_limits[agent_name]) * 100, 1)
            if eff_limit is None:
                eff_limit = agent_limits[agent_name]
                eff_curr_cost = agent_cost
        elif session_limit and session_limit > 0:
            utilization = round((sess_cost / session_limit) * 100, 1)
        elif turn_limit and turn_limit > 0:
            utilization = round((turn_cost / turn_limit) * 100, 1)

        status = {
            "exceeded": False,
            "scope": None,
            "current_cost_usd": eff_curr_cost,
            "budget_limit_usd": eff_limit,
            "utilization_pct": utilization,
        }
        return False, None, status

    @classmethod
    def check_preflight_budget(
        cls,
        model_name: str,
        estimated_prompt_tokens: int,
        estimated_output_tokens: int = 0,
        estimated_cached_tokens: int = 0,
        run_id: str | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        max_prompt_tokens_override: int | None = None,
    ) -> tuple[bool, str | None, dict[str, Any]]:
        """Pre-flight check before an LLM call is sent over the network.

        Computes the estimated cost of the outgoing prompt (`estimated_call_cost_usd`)
        and checks whether `current_cost_usd + estimated_call_cost_usd` would breach
        the configured `max_prompt_tokens`, `agent_budgets`, `session_budget`, or `turn_budget`.

        Returns: (is_exceeded, reason_str, preflight_status_dict)
        """
        budget_info = cls.get_budget(session_id)
        session_limit = budget_info.get("session")
        turn_limit = budget_info.get("turn")
        agent_limits: dict[str, float] = budget_info.get("agents", {})
        max_prompt_tokens = (
            max_prompt_tokens_override
            if max_prompt_tokens_override is not None
            else budget_info.get("max_prompt_tokens")
        )

        est_call_cost, est_gross_cost, _ = cls.calculate_call_cost_and_savings(
            model_name=model_name,
            prompt_tokens=max(0, int(estimated_prompt_tokens)),
            completion_tokens=max(0, int(estimated_output_tokens)),
            cached_tokens=max(0, int(estimated_cached_tokens)),
        )

        with cls._lock:
            now_ns = time.perf_counter_ns()
            for tid in (run_id, session_id):
                if tid and tid in cls._active_runs:
                    cls._active_runs[tid]["_preflight_ts_ns"] = now_ns
            sess_cost = 0.0
            agent_cost = 0.0
            if session_id and session_id in cls._active_runs:
                sess_run = cls._active_runs[session_id]
                sess_cost = sess_run.get("total_cost_usd", 0.0)
                if agent_name and "breakdown_by_agent" in sess_run:
                    agent_cost = sess_run["breakdown_by_agent"].get(agent_name, {}).get("total_cost_usd", 0.0)

            turn_cost = 0.0
            if run_id and run_id in cls._active_runs:
                turn_run = cls._active_runs[run_id]
                turn_cost = turn_run.get("total_cost_usd", 0.0)
                if agent_name and not agent_cost and "breakdown_by_agent" in turn_run:
                    agent_cost = turn_run["breakdown_by_agent"].get(agent_name, {}).get("total_cost_usd", 0.0)

        projected_sess_cost = round(sess_cost + est_call_cost, 7)
        projected_turn_cost = round(turn_cost + est_call_cost, 7)
        projected_agent_cost = round(agent_cost + est_call_cost, 7)

        base_meta = {
            "model": model_name,
            "agent_name": agent_name,
            "estimated_prompt_tokens": int(estimated_prompt_tokens),
            "estimated_cached_tokens": int(estimated_cached_tokens),
            "estimated_call_cost_usd": est_call_cost,
            "estimated_gross_cost_usd": est_gross_cost,
            "current_session_cost_usd": sess_cost,
            "current_turn_cost_usd": turn_cost,
            "current_agent_cost_usd": agent_cost,
            "projected_session_cost_usd": projected_sess_cost,
            "projected_turn_cost_usd": projected_turn_cost,
            "projected_agent_cost_usd": projected_agent_cost,
            "max_prompt_tokens": max_prompt_tokens,
        }

        # 1. Check max_prompt_tokens ceiling
        if max_prompt_tokens is not None and estimated_prompt_tokens > max_prompt_tokens:
            reason = (
                f"Pre-flight prompt token limit of {max_prompt_tokens:,} exceeded "
                f"(estimated input: {estimated_prompt_tokens:,} tokens on {model_name}, "
                f"est. call cost: ${est_call_cost:.4f})"
            )
            status = {
                **base_meta,
                "exceeded": True,
                "scope": "max_prompt_tokens",
                "current_cost_usd": sess_cost,
                "projected_cost_usd": projected_sess_cost,
                "budget_limit_usd": session_limit or turn_limit,
                "utilization_pct": round((estimated_prompt_tokens / max_prompt_tokens) * 100, 1)
                if max_prompt_tokens > 0
                else 100.0,
            }
            return True, reason, status

        # 2. Check agent limit
        if agent_name and agent_name in agent_limits:
            agent_limit = agent_limits[agent_name]
            if projected_agent_cost >= agent_limit:
                reason = (
                    f"Pre-flight Agent '{agent_name}' budget limit of ${agent_limit:.4f} would be exceeded "
                    f"(current: ${agent_cost:.4f} + est. call: ${est_call_cost:.4f} = projected: ${projected_agent_cost:.4f}; "
                    f"est. input: {estimated_prompt_tokens:,} tokens on {model_name})"
                )
                status = {
                    **base_meta,
                    "exceeded": True,
                    "scope": "agent",
                    "current_cost_usd": agent_cost,
                    "projected_cost_usd": projected_agent_cost,
                    "budget_limit_usd": agent_limit,
                    "utilization_pct": round((projected_agent_cost / agent_limit) * 100, 1)
                    if agent_limit > 0
                    else 100.0,
                }
                return True, reason, status

        # 3. Check session limit
        if session_limit is not None and projected_sess_cost >= session_limit:
            reason = (
                f"Pre-flight Session budget limit of ${session_limit:.4f} would be exceeded "
                f"(current: ${sess_cost:.4f} + est. call: ${est_call_cost:.4f} = projected: ${projected_sess_cost:.4f}; "
                f"est. input: {estimated_prompt_tokens:,} tokens on {model_name})"
            )
            status = {
                **base_meta,
                "exceeded": True,
                "scope": "session",
                "current_cost_usd": sess_cost,
                "projected_cost_usd": projected_sess_cost,
                "budget_limit_usd": session_limit,
                "utilization_pct": round((projected_sess_cost / session_limit) * 100, 1)
                if session_limit > 0
                else 100.0,
            }
            return True, reason, status

        # 4. Check turn limit
        if turn_limit is not None and projected_turn_cost >= turn_limit:
            reason = (
                f"Pre-flight Turn budget limit of ${turn_limit:.4f} would be exceeded "
                f"(current: ${turn_cost:.4f} + est. call: ${est_call_cost:.4f} = projected: ${projected_turn_cost:.4f}; "
                f"est. input: {estimated_prompt_tokens:,} tokens on {model_name})"
            )
            status = {
                **base_meta,
                "exceeded": True,
                "scope": "turn",
                "current_cost_usd": turn_cost,
                "projected_cost_usd": projected_turn_cost,
                "budget_limit_usd": turn_limit,
                "utilization_pct": round((projected_turn_cost / turn_limit) * 100, 1)
                if turn_limit > 0
                else 100.0,
            }
            return True, reason, status

        utilization = 0.0
        eff_limit: float | None = session_limit if session_limit is not None else turn_limit
        eff_curr: float = sess_cost if (session_limit is not None or run_id is None) else turn_cost
        eff_proj: float = projected_sess_cost if (session_limit is not None or run_id is None) else projected_turn_cost
        if agent_name and agent_name in agent_limits and agent_limits[agent_name] > 0:
            utilization = round((projected_agent_cost / agent_limits[agent_name]) * 100, 1)
            if eff_limit is None:
                eff_limit = agent_limits[agent_name]
                eff_curr = agent_cost
                eff_proj = projected_agent_cost
        elif session_limit and session_limit > 0:
            utilization = round((projected_sess_cost / session_limit) * 100, 1)
        elif turn_limit and turn_limit > 0:
            utilization = round((projected_turn_cost / turn_limit) * 100, 1)

        status = {
            **base_meta,
            "exceeded": False,
            "scope": None,
            "current_cost_usd": eff_curr,
            "projected_cost_usd": eff_proj,
            "budget_limit_usd": eff_limit,
            "utilization_pct": utilization,
        }
        return False, None, status

    @classmethod
    def record_preflight_event(
        cls,
        run_id: str | None,
        session_id: str | None,
        action: str,
        estimated_prompt_tokens: int,
        avoided_cost_usd: float,
    ) -> None:
        """Records pre-flight blocks or downgrades onto the turn and session runs."""
        target_ids = [tid for tid in (run_id, session_id) if tid]
        with cls._lock:
            for tid in set(target_ids):
                if tid not in cls._active_runs:
                    cls._active_runs[tid] = cls._create_empty_run(tid)
                run = cls._active_runs[tid]
                if action == "blocked":
                    run["preflight_blocks_count"] = run.get("preflight_blocks_count", 0) + 1
                elif action == "downgraded":
                    run["preflight_downgrades_count"] = run.get("preflight_downgrades_count", 0) + 1
                run["preflight_avoided_tokens"] = run.get("preflight_avoided_tokens", 0) + max(
                    0, int(estimated_prompt_tokens)
                )
                run["preflight_avoided_cost_usd"] = round(
                    run.get("preflight_avoided_cost_usd", 0.0) + max(0.0, float(avoided_cost_usd)), 7
                )

    @staticmethod
    def _compute_percentile_ms(values: list[float], percentile: float = 95.0) -> float:
        """Computes a percentile (e.g. P95) from a list of millisecond latency samples."""
        if not values:
            return 0.0
        sorted_vals = sorted(float(v) for v in values)
        if len(sorted_vals) == 1:
            return round(sorted_vals[0], 2)
        idx = (percentile / 100.0) * (len(sorted_vals) - 1)
        lower = int(idx)
        upper = min(lower + 1, len(sorted_vals) - 1)
        weight = idx - lower
        val = sorted_vals[lower] * (1.0 - weight) + sorted_vals[upper] * weight
        return round(val, 2)

    @classmethod
    def _strip_internal_latency_keys(cls, data: dict[str, Any]) -> None:
        """Removes internal timing buffers before returning or exporting summaries."""
        for k in (
            "_start_ts_ns",
            "_preflight_ts_ns",
            "_llm_latencies_ms",
            "_ttft_latencies_ms",
            "_timed_output_tokens",
            "_timed_total_tokens",
        ):
            data.pop(k, None)
        for bd_key in ("breakdown_by_model", "breakdown_by_agent"):
            bd = data.get(bd_key)
            if isinstance(bd, dict):
                for item in bd.values():
                    if isinstance(item, dict):
                        for k in (
                            "_llm_latencies_ms",
                            "_ttft_latencies_ms",
                            "_timed_output_tokens",
                            "_timed_total_tokens",
                        ):
                            item.pop(k, None)

    @classmethod
    def _apply_llm_latency_to_run(
        cls,
        run: dict[str, Any],
        model_name: str,
        completion_tokens: int,
        thoughts_tokens: int,
        total_tokens: int,
        latency_ms: float | None,
        ttft_ms: float | None,
        agent_name: str | None = None,
    ) -> None:
        """Updates run, model, and agent latency, TTFT, and token throughput metrics."""
        eff_lat = round(float(latency_ms), 2) if (latency_ms is not None and latency_ms > 0) else 0.0
        eff_ttft = round(float(ttft_ms), 2) if (ttft_ms is not None and ttft_ms > 0) else 0.0
        out_tokens = int(completion_tokens or 0) + int(thoughts_tokens or 0)

        if eff_lat > 0:
            run["llm_latency_ms"] = round(run.get("llm_latency_ms", 0.0) + eff_lat, 2)
            lats = run.setdefault("_llm_latencies_ms", [])
            if len(lats) >= 1_000:
                lats.pop(0)
            lats.append(eff_lat)
            run["avg_llm_latency_ms"] = round(sum(lats) / len(lats), 2)
            run["p95_llm_latency_ms"] = cls._compute_percentile_ms(lats, 95.0)
            run["_timed_output_tokens"] = run.get("_timed_output_tokens", 0) + out_tokens
            run["_timed_total_tokens"] = run.get("_timed_total_tokens", 0) + int(total_tokens or 0)
            llm_sec = run["llm_latency_ms"] / 1000.0
            if llm_sec > 0:
                run["output_tokens_per_sec"] = round(run["_timed_output_tokens"] / llm_sec, 2)
                run["total_tokens_per_sec"] = round(run["_timed_total_tokens"] / llm_sec, 2)
            if run.get("turn_latency_ms", 0.0) <= 0:
                run["latency_ms"] = round(
                    run.get("llm_latency_ms", 0.0) + run.get("tool_latency_ms", 0.0), 2
                )

        if eff_ttft > 0:
            run["ttft_ms"] = eff_ttft
            ttfts = run.setdefault("_ttft_latencies_ms", [])
            if len(ttfts) >= 1_000:
                ttfts.pop(0)
            ttfts.append(eff_ttft)
            run["avg_ttft_ms"] = round(sum(ttfts) / len(ttfts), 2)

        m = run.get("breakdown_by_model", {}).get(model_name)
        if isinstance(m, dict):
            m.setdefault("llm_latency_ms", 0.0)
            m.setdefault("avg_llm_latency_ms", 0.0)
            m.setdefault("p95_llm_latency_ms", 0.0)
            m.setdefault("ttft_ms", 0.0)
            m.setdefault("avg_ttft_ms", 0.0)
            m.setdefault("output_tokens_per_sec", 0.0)
            m.setdefault("total_tokens_per_sec", 0.0)
            if eff_lat > 0:
                m["llm_latency_ms"] = round(m.get("llm_latency_ms", 0.0) + eff_lat, 2)
                m_lats = m.setdefault("_llm_latencies_ms", [])
                if len(m_lats) >= 1_000:
                    m_lats.pop(0)
                m_lats.append(eff_lat)
                m["avg_llm_latency_ms"] = round(sum(m_lats) / len(m_lats), 2)
                m["p95_llm_latency_ms"] = cls._compute_percentile_ms(m_lats, 95.0)
                m["_timed_output_tokens"] = m.get("_timed_output_tokens", 0) + out_tokens
                m["_timed_total_tokens"] = m.get("_timed_total_tokens", 0) + int(total_tokens or 0)
                m_sec = m["llm_latency_ms"] / 1000.0
                if m_sec > 0:
                    m["output_tokens_per_sec"] = round(m["_timed_output_tokens"] / m_sec, 2)
                    m["total_tokens_per_sec"] = round(m["_timed_total_tokens"] / m_sec, 2)
            if eff_ttft > 0:
                m["ttft_ms"] = eff_ttft
                m_ttfts = m.setdefault("_ttft_latencies_ms", [])
                if len(m_ttfts) >= 1_000:
                    m_ttfts.pop(0)
                m_ttfts.append(eff_ttft)
                m["avg_ttft_ms"] = round(sum(m_ttfts) / len(m_ttfts), 2)

        if agent_name:
            a = run.get("breakdown_by_agent", {}).get(agent_name)
            if isinstance(a, dict):
                a.setdefault("llm_latency_ms", 0.0)
                a.setdefault("tool_latency_ms", 0.0)
                a.setdefault("latency_ms", 0.0)
                a.setdefault("avg_llm_latency_ms", 0.0)
                a.setdefault("p95_llm_latency_ms", 0.0)
                a.setdefault("ttft_ms", 0.0)
                a.setdefault("avg_ttft_ms", 0.0)
                a.setdefault("output_tokens_per_sec", 0.0)
                a.setdefault("total_tokens_per_sec", 0.0)
                if eff_lat > 0:
                    a["llm_latency_ms"] = round(a.get("llm_latency_ms", 0.0) + eff_lat, 2)
                    a["latency_ms"] = round(
                        a.get("llm_latency_ms", 0.0) + a.get("tool_latency_ms", 0.0), 2
                    )
                    a_lats = a.setdefault("_llm_latencies_ms", [])
                    if len(a_lats) >= 1_000:
                        a_lats.pop(0)
                    a_lats.append(eff_lat)
                    a["avg_llm_latency_ms"] = round(sum(a_lats) / len(a_lats), 2)
                    a["p95_llm_latency_ms"] = cls._compute_percentile_ms(a_lats, 95.0)
                    a["_timed_output_tokens"] = a.get("_timed_output_tokens", 0) + out_tokens
                    a["_timed_total_tokens"] = a.get("_timed_total_tokens", 0) + int(total_tokens or 0)
                    a_sec = a["llm_latency_ms"] / 1000.0
                    if a_sec > 0:
                        a["output_tokens_per_sec"] = round(a["_timed_output_tokens"] / a_sec, 2)
                        a["total_tokens_per_sec"] = round(a["_timed_total_tokens"] / a_sec, 2)
                if eff_ttft > 0:
                    a["ttft_ms"] = eff_ttft
                    a_ttfts = a.setdefault("_ttft_latencies_ms", [])
                    if len(a_ttfts) >= 1_000:
                        a_ttfts.pop(0)
                    a_ttfts.append(eff_ttft)
                    a["avg_ttft_ms"] = round(sum(a_ttfts) / len(a_ttfts), 2)

    @classmethod
    def _apply_tool_latency_to_run(
        cls,
        run: dict[str, Any],
        latency_ms: float | None,
        task_name: str | None = None,
        agent_name: str | None = None,
        tool_name: str | None = None,
        update_run_total: bool = True,
    ) -> None:
        """Updates tool execution latency across run, agent, and tool breakdowns."""
        if latency_ms is None or latency_ms <= 0:
            return
        eff_lat = round(float(latency_ms), 2)
        if update_run_total:
            run["tool_latency_ms"] = round(run.get("tool_latency_ms", 0.0) + eff_lat, 2)
            if run.get("turn_latency_ms", 0.0) <= 0:
                run["latency_ms"] = round(
                    run.get("llm_latency_ms", 0.0) + run.get("tool_latency_ms", 0.0), 2
                )

        eff_tool = (task_name or tool_name or "tool").strip()
        eff_agent_key = (agent_name or run.get("root_agent_name") or "root_agent").strip()
        tool_bd = run.get("breakdown_by_tool", {})
        t_item = tool_bd.get(eff_agent_key, {}).get(eff_tool)
        if isinstance(t_item, dict) and (update_run_total or "latency_ms" not in t_item):
            t_item["latency_ms"] = round(t_item.get("latency_ms", 0.0) + eff_lat, 2)
            t_item["avg_latency_ms"] = round(
                t_item["latency_ms"] / max(1, int(t_item.get("calls", 1))), 2
            )

        if agent_name:
            a = run.get("breakdown_by_agent", {}).get(agent_name)
            if isinstance(a, dict):
                if update_run_total:
                    a["tool_latency_ms"] = round(a.get("tool_latency_ms", 0.0) + eff_lat, 2)
                    a["latency_ms"] = round(
                        a.get("llm_latency_ms", 0.0) + a.get("tool_latency_ms", 0.0), 2
                    )
                a_tools = a.get("tools", {})
                at_item = a_tools.get(eff_tool)
                if isinstance(at_item, dict) and (update_run_total or "latency_ms" not in at_item):
                    at_item["latency_ms"] = round(at_item.get("latency_ms", 0.0) + eff_lat, 2)
                    at_item["avg_latency_ms"] = round(
                        at_item["latency_ms"] / max(1, int(at_item.get("calls", 1))), 2
                    )
                    a["breakdown_by_tool"] = {agent_name: copy.deepcopy(a_tools)}

    @classmethod
    def record_tool_latency(
        cls,
        run_id: str | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        tool_name: str | None = None,
        latency_ms: float | None = None,
    ) -> float:
        """Records tool execution latency onto the run and agent even for $0.00 / non-billable tools."""
        if not cls._enabled or latency_ms is None or latency_ms <= 0:
            return 0.0
        eff_lat = round(float(latency_ms), 2)
        effective_id = run_id or "default_session"
        with cls._lock:
            if effective_id not in cls._active_runs:
                cls._active_runs[effective_id] = cls._create_empty_run(effective_id)
            cls._apply_tool_latency_to_run(
                cls._active_runs[effective_id],
                latency_ms=eff_lat,
                task_name=tool_name,
                agent_name=agent_name,
                tool_name=tool_name,
                update_run_total=True,
            )
            if session_id and session_id != effective_id:
                if session_id not in cls._active_runs:
                    cls._active_runs[session_id] = cls._create_empty_run(session_id)
                cls._apply_tool_latency_to_run(
                    cls._active_runs[session_id],
                    latency_ms=eff_lat,
                    task_name=tool_name,
                    agent_name=agent_name,
                    tool_name=tool_name,
                    update_run_total=True,
                )
        return eff_lat

    @classmethod
    def record_turn_latency(
        cls,
        run_id: str | None = None,
        session_id: str | None = None,
        latency_ms: float | None = None,
    ) -> float:
        """Records wall-clock turn/run latency in milliseconds.

        If `latency_ms` is omitted, automatically measures elapsed time since `start_run` / `start_turn`.
        """
        if not cls._enabled:
            return 0.0
        effective_id = run_id or session_id or "default_session"
        now_ns = time.perf_counter_ns()
        with cls._lock:
            if effective_id not in cls._active_runs:
                cls._active_runs[effective_id] = cls._create_empty_run(effective_id)
            turn_run = cls._active_runs[effective_id]
            if latency_ms is not None and latency_ms >= 0:
                eff_lat = round(float(latency_ms), 2)
            else:
                start_ns = turn_run.get("_start_ts_ns")
                eff_lat = (
                    round(max(0.0, (now_ns - int(start_ns)) / 1_000_000.0), 2)
                    if start_ns is not None
                    else 0.0
                )
            if eff_lat > 0:
                turn_run["turn_latency_ms"] = eff_lat
                turn_run["latency_ms"] = eff_lat
                if session_id and session_id != effective_id:
                    if session_id not in cls._active_runs:
                        cls._active_runs[session_id] = cls._create_empty_run(session_id)
                    sess_run = cls._active_runs[session_id]
                    sess_run["turn_latency_ms"] = round(
                        sess_run.get("turn_latency_ms", 0.0) + eff_lat, 2
                    )
                    sess_run["latency_ms"] = sess_run["turn_latency_ms"]
            return eff_lat

    @classmethod
    def track_llm_call(
        cls,
        run_id: str | None = None,
        model_name: str = "gemini-2.5-flash",
        session_id: str | None = None,
        agent_name: str | None = None,
        task_name: str | None = None,
    ) -> _TrackedLLMCall:
        """Sync/async context manager to auto-measure LLM latency, streaming TTFT, and token throughput."""
        return _TrackedLLMCall(
            tracker_cls=cls,
            run_id=run_id,
            model_name=model_name,
            session_id=session_id,
            agent_name=agent_name,
            task_name=task_name,
        )

    @classmethod
    def track_tool_call(
        cls,
        run_id: str | None,
        tool_name: str,
        count: int = 1,
        task_name: str | None = None,
        custom_cost_usd: float | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        provider: str | None = None,
    ) -> _TrackedToolCall:
        """Sync/async context manager to auto-measure tool execution latency and fee."""
        return _TrackedToolCall(
            tracker_cls=cls,
            run_id=run_id,
            tool_name=tool_name,
            count=count,
            task_name=task_name,
            custom_cost_usd=custom_cost_usd,
            session_id=session_id,
            agent_name=agent_name,
            provider=provider,
        )

    @classmethod
    def calculate_call_cost(
        cls,
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        cache_creation_tokens: int = 0,
    ) -> float:
        """Calculates exact call cost in USD given token counts and applicable tier rules."""
        net_cost, _, _ = cls.calculate_call_cost_and_savings(
            model_name=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            cache_creation_tokens=cache_creation_tokens,
        )
        return net_cost

    @classmethod
    def calculate_call_cost_and_savings(
        cls,
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        cache_creation_tokens: int = 0,
    ) -> tuple[float, float, float]:
        """Calculates (net_cost_usd, gross_cost_usd, savings_usd).

        gross_cost_usd is the cost if cached_tokens were billed at the regular input rate.
        savings_usd is (gross_cost_usd - net_cost_usd).
        """
        prompt_tokens = max(0, int(prompt_tokens or 0))
        completion_tokens = max(0, int(completion_tokens or 0))
        cached_tokens = max(0, int(cached_tokens or 0))
        cache_creation_tokens = max(0, int(cache_creation_tokens or 0))

        card = cls._registry.resolve_model(model_name)
        discount_mult = cls._registry.get_effective_discount(card.provider)

        non_cached_prompt = max(0, prompt_tokens - cached_tokens - cache_creation_tokens)

        # Evaluate > 200k context tier if supported, else > 128k tier if supported, else base tier
        if prompt_tokens > 200_000 and card.input_per_1m_gt_200k is not None:
            input_rate = card.input_per_1m_gt_200k
            output_rate = card.output_per_1m_gt_200k if card.output_per_1m_gt_200k is not None else card.output_per_1m
            cached_rate = card.cached_input_per_1m_gt_200k if card.cached_input_per_1m_gt_200k is not None else card.cached_input_per_1m
        elif prompt_tokens > 128_000 and card.input_per_1m_gt_128k is not None:
            input_rate = card.input_per_1m_gt_128k
            output_rate = card.output_per_1m_gt_128k if card.output_per_1m_gt_128k is not None else card.output_per_1m
            cached_rate = card.cached_input_per_1m_gt_128k if card.cached_input_per_1m_gt_128k is not None else card.cached_input_per_1m
        else:
            input_rate = card.input_per_1m
            output_rate = card.output_per_1m
            cached_rate = card.cached_input_per_1m

        cache_write_rate = (
            card.cache_creation_per_1m
            if card.cache_creation_per_1m is not None
            else (input_rate * 1.25)
        )

        cost_prompt = (non_cached_prompt / 1_000_000.0) * input_rate * discount_mult
        cost_cached = (cached_tokens / 1_000_000.0) * cached_rate * discount_mult
        cost_cache_create = (cache_creation_tokens / 1_000_000.0) * cache_write_rate * discount_mult
        cost_output = (completion_tokens / 1_000_000.0) * output_rate * discount_mult

        net_cost = round(cost_prompt + cost_cached + cost_cache_create + cost_output, 7)

        # Gross cost: prompt tokens charged at standard input_rate (or cache_write_rate for cache creation)
        gross_prompt = (
            ((prompt_tokens - cache_creation_tokens) / 1_000_000.0) * input_rate * discount_mult
            + cost_cache_create
        )
        gross_cost = round(gross_prompt + cost_output, 7)
        savings = max(0.0, round(gross_cost - net_cost, 7))

        return net_cost, gross_cost, savings

    @classmethod
    def _make_empty_run_dict(cls, run_id: str, scope: str = "session", session_id: str | None = None) -> dict[str, Any]:
        """Constructs an empty run dictionary without mutating `_active_runs`."""
        return {
            "run_id": run_id,
            "scope": scope,
            "session_id": session_id or run_id,
            "status": "pending",
            "is_failure": False,
            "error": None,
            "total_calls": 0,
            "total_tool_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "thoughts_tokens": 0,
            "cached_tokens": 0,
            "cache_creation_tokens": 0,
            "total_tokens": 0,
            "llm_cost_usd": 0.0,
            "tool_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "gross_cost_usd": 0.0,
            "savings_usd": 0.0,
            "savings_pct": 0.0,
            "currency": "USD",
            "latency_ms": 0.0,
            "llm_latency_ms": 0.0,
            "tool_latency_ms": 0.0,
            "turn_latency_ms": 0.0,
            "avg_llm_latency_ms": 0.0,
            "p95_llm_latency_ms": 0.0,
            "ttft_ms": 0.0,
            "avg_ttft_ms": 0.0,
            "output_tokens_per_sec": 0.0,
            "total_tokens_per_sec": 0.0,
            "_start_ts_ns": time.perf_counter_ns(),
            "breakdown_by_model": {},
            "breakdown_by_agent": {},
            "breakdown_by_tool": {},
            "breakdown_by_task": {},
        }

    @classmethod
    def _evict_active_runs_if_needed(cls, incoming_id: str) -> None:
        """Evicts oldest ephemeral turn runs first before evicting oldest inactive sessions."""
        if incoming_id in cls._active_runs:
            return
        while len(cls._active_runs) >= cls.MAX_ACTIVE_SESSIONS:
            turn_key = next(
                (k for k, v in cls._active_runs.items() if v.get("scope") == "turn"),
                None,
            )
            victim = turn_key if turn_key is not None else next(iter(cls._active_runs))
            cls._active_runs.pop(victim, None)

    @classmethod
    def _touch_active_run(cls, run_id: str) -> None:
        """Refreshes insertion order so active sessions stay at the MRU end of `_active_runs`."""
        if run_id in cls._active_runs:
            cls._active_runs[run_id] = cls._active_runs.pop(run_id)

    @classmethod
    def _create_empty_run(cls, run_id: str, scope: str = "session", session_id: str | None = None) -> dict[str, Any]:
        cls._evict_active_runs_if_needed(run_id)
        return cls._make_empty_run_dict(run_id, scope=scope, session_id=session_id)

    @classmethod
    def _apply_usage_to_run(
        cls,
        run: dict[str, Any],
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        thoughts_tokens: int,
        cached_tokens: int,
        total_tokens: int,
        call_cost: float,
        gross_cost: float,
        savings: float,
        task_name: str | None,
        agent_name: str | None = None,
        cache_creation_tokens: int = 0,
    ) -> None:
        run["total_calls"] += 1
        run["prompt_tokens"] += prompt_tokens
        run["completion_tokens"] += completion_tokens
        run["thoughts_tokens"] = run.get("thoughts_tokens", 0) + thoughts_tokens
        run["cached_tokens"] += cached_tokens
        run["cache_creation_tokens"] = run.get("cache_creation_tokens", 0) + cache_creation_tokens
        run["total_tokens"] += total_tokens
        run["llm_cost_usd"] = round(run["llm_cost_usd"] + call_cost, 7)
        run["total_cost_usd"] = round(run["total_cost_usd"] + call_cost, 7)
        run["gross_cost_usd"] = round(run.get("gross_cost_usd", 0.0) + gross_cost, 7)
        run["savings_usd"] = round(run.get("savings_usd", 0.0) + savings, 7)
        if run["gross_cost_usd"] > 0:
            run["savings_pct"] = round((run["savings_usd"] / run["gross_cost_usd"]) * 100, 1)

        # Model breakdown
        m = run["breakdown_by_model"].setdefault(
            model_name,
            {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "thoughts_tokens": 0,
                "cached_tokens": 0,
                "cache_creation_tokens": 0,
                "total_tokens": 0,
                "llm_cost_usd": 0.0,
                "total_cost_usd": 0.0,
                "gross_cost_usd": 0.0,
                "savings_usd": 0.0,
                "savings_pct": 0.0,
            },
        )
        m["calls"] += 1
        m["prompt_tokens"] += prompt_tokens
        m["completion_tokens"] += completion_tokens
        m["thoughts_tokens"] = m.get("thoughts_tokens", 0) + thoughts_tokens
        m["cached_tokens"] += cached_tokens
        m["cache_creation_tokens"] = m.get("cache_creation_tokens", 0) + cache_creation_tokens
        m["total_tokens"] = m.get("total_tokens", 0) + total_tokens
        m["llm_cost_usd"] = round(m.get("llm_cost_usd", 0.0) + call_cost, 7)
        m["total_cost_usd"] = round(m["total_cost_usd"] + call_cost, 7)
        m["gross_cost_usd"] = round(m.get("gross_cost_usd", 0.0) + gross_cost, 7)
        m["savings_usd"] = round(m.get("savings_usd", 0.0) + savings, 7)
        if m["gross_cost_usd"] > 0:
            m["savings_pct"] = round((m["savings_usd"] / m["gross_cost_usd"]) * 100, 1)

        # Agent breakdown
        if agent_name:
            eff_sess_id = run.get("session_id") or run.get("run_id")
            if not run.get("root_agent_name"):
                _, inferred_root = cls.get_agent_hierarchy(agent_name, session_id=eff_sess_id)
                run["root_agent_name"] = inferred_root or agent_name
            eff_root = run.get("root_agent_name") or agent_name
            parent_from_reg, _ = cls.get_agent_hierarchy(agent_name, session_id=eff_sess_id)
            eff_parent = None if agent_name == eff_root else (parent_from_reg or eff_root)

            a = run["breakdown_by_agent"].setdefault(
                agent_name,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "thoughts_tokens": 0,
                    "cached_tokens": 0,
                    "cache_creation_tokens": 0,
                    "total_tokens": 0,
                    "llm_cost_usd": 0.0,
                    "tool_cost_usd": 0.0,
                    "total_cost_usd": 0.0,
                    "gross_cost_usd": 0.0,
                    "savings_usd": 0.0,
                    "savings_pct": 0.0,
                    "models": [],
                    "model_name": None,
                    "breakdown_by_model": {},
                    "tools": {},
                    "breakdown_by_tool": {},
                    "root_agent_name": eff_root,
                    "parent_agent_name": eff_parent,
                    "agent_role": "root_self" if agent_name == eff_root else "sub_agent",
                },
            )
            a["root_agent_name"] = eff_root
            a["parent_agent_name"] = eff_parent
            a["agent_role"] = "root_self" if agent_name == eff_root else "sub_agent"
            a["calls"] += 1
            if "models" not in a:
                a["models"] = []
            if model_name not in a["models"]:
                a["models"].append(model_name)
            a["model_name"] = a["models"][0] if len(a["models"]) == 1 else ", ".join(a["models"])
            am = a.setdefault("breakdown_by_model", {}).setdefault(
                model_name,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "thoughts_tokens": 0,
                    "cached_tokens": 0,
                    "cache_creation_tokens": 0,
                    "total_tokens": 0,
                    "llm_cost_usd": 0.0,
                    "gross_cost_usd": 0.0,
                    "savings_usd": 0.0,
                },
            )
            am["calls"] += 1
            am["prompt_tokens"] += prompt_tokens
            am["completion_tokens"] += completion_tokens
            am["thoughts_tokens"] += thoughts_tokens
            am["cached_tokens"] += cached_tokens
            am["cache_creation_tokens"] = am.get("cache_creation_tokens", 0) + cache_creation_tokens
            am["total_tokens"] += total_tokens
            am["llm_cost_usd"] = round(am["llm_cost_usd"] + call_cost, 7)
            am["gross_cost_usd"] = round(am["gross_cost_usd"] + gross_cost, 7)
            am["savings_usd"] = round(am["savings_usd"] + savings, 7)

            a["prompt_tokens"] += prompt_tokens
            a["completion_tokens"] += completion_tokens
            a["thoughts_tokens"] = a.get("thoughts_tokens", 0) + thoughts_tokens
            a["cached_tokens"] += cached_tokens
            a["cache_creation_tokens"] = a.get("cache_creation_tokens", 0) + cache_creation_tokens
            a["total_tokens"] += total_tokens
            a["llm_cost_usd"] = round(a["llm_cost_usd"] + call_cost, 7)
            a["total_cost_usd"] = round(a["total_cost_usd"] + call_cost, 7)
            a["gross_cost_usd"] = round(a.get("gross_cost_usd", 0.0) + gross_cost, 7)
            a["savings_usd"] = round(a.get("savings_usd", 0.0) + savings, 7)
            if a["gross_cost_usd"] > 0:
                a["savings_pct"] = round((a["savings_usd"] / a["gross_cost_usd"]) * 100, 1)

        # Task breakdown
        if task_name:
            t = run["breakdown_by_task"].setdefault(
                task_name,
                {"calls": 0, "total_tokens": 0, "total_cost_usd": 0.0, "savings_usd": 0.0},
            )
            t["calls"] += 1
            t["total_tokens"] += total_tokens
            t["total_cost_usd"] = round(t["total_cost_usd"] + call_cost, 7)
            t["savings_usd"] = round(t.get("savings_usd", 0.0) + savings, 7)

    @classmethod
    def _apply_tool_to_run(
        cls,
        run: dict[str, Any],
        count: int,
        total_tool_fee: float,
        task_name: str | None,
        agent_name: str | None = None,
        tool_name: str | None = None,
    ) -> None:
        run["total_tool_calls"] += count
        run["tool_cost_usd"] = round(run["tool_cost_usd"] + total_tool_fee, 7)
        run["total_cost_usd"] = round(run["total_cost_usd"] + total_tool_fee, 7)
        run["gross_cost_usd"] = round(run.get("gross_cost_usd", 0.0) + total_tool_fee, 7)
        if run["gross_cost_usd"] > 0:
            run["savings_pct"] = round((run.get("savings_usd", 0.0) / run["gross_cost_usd"]) * 100, 1)

        eff_tool = (task_name or tool_name or "tool").strip()
        eff_agent_key = (agent_name or run.get("root_agent_name") or "root_agent").strip()

        tool_bd = run.setdefault("breakdown_by_tool", {})
        agent_tools = tool_bd.setdefault(eff_agent_key, {})
        t_item = agent_tools.setdefault(
            eff_tool,
            {"calls": 0, "total_cost_usd": 0.0},
        )
        t_item["calls"] += count
        t_item["total_cost_usd"] = round(t_item["total_cost_usd"] + total_tool_fee, 7)

        if agent_name:
            eff_sess_id = run.get("session_id") or run.get("run_id")
            if not run.get("root_agent_name"):
                _, inferred_root = cls.get_agent_hierarchy(agent_name, session_id=eff_sess_id)
                run["root_agent_name"] = inferred_root or agent_name
            eff_root = run.get("root_agent_name") or agent_name
            parent_from_reg, _ = cls.get_agent_hierarchy(agent_name, session_id=eff_sess_id)
            eff_parent = None if agent_name == eff_root else (parent_from_reg or eff_root)

            a = run["breakdown_by_agent"].setdefault(
                agent_name,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "thoughts_tokens": 0,
                    "cached_tokens": 0,
                    "total_tokens": 0,
                    "llm_cost_usd": 0.0,
                    "tool_cost_usd": 0.0,
                    "total_cost_usd": 0.0,
                    "gross_cost_usd": 0.0,
                    "savings_usd": 0.0,
                    "savings_pct": 0.0,
                    "tools": {},
                    "breakdown_by_tool": {},
                    "root_agent_name": eff_root,
                    "parent_agent_name": eff_parent,
                    "agent_role": "root_self" if agent_name == eff_root else "sub_agent",
                },
            )
            a["root_agent_name"] = eff_root
            a["parent_agent_name"] = eff_parent
            a["agent_role"] = "root_self" if agent_name == eff_root else "sub_agent"
            a["tool_calls"] = a.get("tool_calls", 0) + count
            a["tool_cost_usd"] = round(a["tool_cost_usd"] + total_tool_fee, 7)
            a["total_cost_usd"] = round(a["total_cost_usd"] + total_tool_fee, 7)
            a["gross_cost_usd"] = round(a.get("gross_cost_usd", 0.0) + total_tool_fee, 7)
            if a["gross_cost_usd"] > 0:
                a["savings_pct"] = round((a.get("savings_usd", 0.0) / a["gross_cost_usd"]) * 100, 1)
            a_tools = a.setdefault("tools", {})
            at_item = a_tools.setdefault(eff_tool, {"calls": 0, "total_cost_usd": 0.0})
            at_item["calls"] += count
            at_item["total_cost_usd"] = round(at_item["total_cost_usd"] + total_tool_fee, 7)
            a["breakdown_by_tool"] = {agent_name: copy.deepcopy(a_tools)}

        if task_name:
            t = run["breakdown_by_task"].setdefault(
                task_name,
                {"calls": 0, "total_tokens": 0, "total_cost_usd": 0.0, "savings_usd": 0.0},
            )
            t["total_cost_usd"] = round(t["total_cost_usd"] + total_tool_fee, 7)

    @classmethod
    def start_run(cls, run_id: str, reset: bool = True) -> None:
        """Initializes a new tracking session for a run/request/session ID."""
        if not cls._enabled:
            return

        with cls._lock:
            if not reset and run_id in cls._active_runs:
                return
            cls._active_runs[run_id] = cls._create_empty_run(run_id)

    @classmethod
    def start_turn(
        cls,
        turn_id: str,
        session_id: str | None = None,
        root_agent_name: str | None = None,
    ) -> None:
        """Initializes a tracking run for a turn (resetting existing turn counts)
        and ensures the session is tracked without resetting previous turns.
        """
        if not cls._enabled:
            return

        is_dual = bool(session_id and session_id != turn_id)
        with cls._lock:
            turn_run = cls._create_empty_run(
                turn_id,
                scope="turn" if is_dual else "session",
                session_id=session_id or turn_id,
            )
            if root_agent_name:
                turn_run["root_agent_name"] = root_agent_name
            cls._active_runs[turn_id] = turn_run
            if is_dual and session_id:
                if session_id not in cls._active_runs:
                    cls._active_runs[session_id] = cls._create_empty_run(session_id, scope="session", session_id=session_id)
                else:
                    cls._touch_active_run(session_id)
                if root_agent_name and not cls._active_runs[session_id].get("root_agent_name"):
                    cls._active_runs[session_id]["root_agent_name"] = root_agent_name

    @classmethod
    def record_usage(
        cls,
        run_id: str | None,
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        thoughts_tokens: int = 0,
        latency_ms: float | None = None,
        ttft_ms: float | None = None,
        task_name: str | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        cache_creation_tokens: int = 0,
    ) -> dict[str, Any]:
        """Records a single LLM invocation. Thread-safe and fast-bypassed when disabled.
        If both run_id (turn) and session_id (session) are provided, records to both.
        """
        if not cls._enabled:
            return {}

        prompt_tokens = max(0, int(prompt_tokens or 0))
        completion_tokens = max(0, int(completion_tokens or 0))
        cached_tokens = max(0, int(cached_tokens or 0))
        thoughts_tokens = max(0, int(thoughts_tokens or 0))
        cache_creation_tokens = max(0, int(cache_creation_tokens or 0))

        total_output_tokens = completion_tokens + thoughts_tokens
        card = cls._registry.resolve_model(model_name)
        is_fallback_rate = bool(getattr(card, "is_fallback", False))
        call_cost, gross_cost, savings = cls.calculate_call_cost_and_savings(
            model_name=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=total_output_tokens,
            cached_tokens=cached_tokens,
            cache_creation_tokens=cache_creation_tokens,
        )
        total_tokens = prompt_tokens + total_output_tokens
        effective_id = run_id or session_id or "default_session"
        is_dual = bool(session_id and session_id != effective_id)

        with cls._lock:
            if effective_id not in cls._active_runs:
                cls._active_runs[effective_id] = cls._create_empty_run(
                    effective_id,
                    scope="turn" if is_dual else "session",
                    session_id=session_id or effective_id,
                )
            if is_dual and session_id:
                if session_id not in cls._active_runs:
                    cls._active_runs[session_id] = cls._create_empty_run(session_id, scope="session", session_id=session_id)
                else:
                    cls._touch_active_run(session_id)

            eff_lat_ms: float | None = latency_ms
            pf_turn_ns = cls._active_runs[effective_id].pop("_preflight_ts_ns", None)
            pf_sess_ns = (
                cls._active_runs[session_id].pop("_preflight_ts_ns", None)
                if (is_dual and session_id)
                else None
            )
            pf_ns = pf_turn_ns if pf_turn_ns is not None else pf_sess_ns
            if eff_lat_ms is None and pf_ns is not None:
                eff_lat_ms = round(max(0.0, (time.perf_counter_ns() - int(pf_ns)) / 1_000_000.0), 2)

            cls._apply_usage_to_run(
                cls._active_runs[effective_id],
                model_name=model_name,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                thoughts_tokens=thoughts_tokens,
                cached_tokens=cached_tokens,
                total_tokens=total_tokens,
                call_cost=call_cost,
                gross_cost=gross_cost,
                savings=savings,
                task_name=task_name,
                agent_name=agent_name,
                cache_creation_tokens=cache_creation_tokens,
            )
            if model_name in cls._active_runs[effective_id].get("breakdown_by_model", {}):
                cls._active_runs[effective_id]["breakdown_by_model"][model_name]["is_fallback_rate"] = is_fallback_rate

            cls._apply_llm_latency_to_run(
                cls._active_runs[effective_id],
                model_name=model_name,
                completion_tokens=completion_tokens,
                thoughts_tokens=thoughts_tokens,
                total_tokens=total_tokens,
                latency_ms=eff_lat_ms,
                ttft_ms=ttft_ms,
                agent_name=agent_name,
            )

            if is_dual and session_id:
                cls._apply_usage_to_run(
                    cls._active_runs[session_id],
                    model_name=model_name,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    thoughts_tokens=thoughts_tokens,
                    cached_tokens=cached_tokens,
                    total_tokens=total_tokens,
                    call_cost=call_cost,
                    gross_cost=gross_cost,
                    savings=savings,
                    task_name=task_name,
                    agent_name=agent_name,
                    cache_creation_tokens=cache_creation_tokens,
                )
                if model_name in cls._active_runs[session_id].get("breakdown_by_model", {}):
                    cls._active_runs[session_id]["breakdown_by_model"][model_name]["is_fallback_rate"] = is_fallback_rate

                cls._apply_llm_latency_to_run(
                    cls._active_runs[session_id],
                    model_name=model_name,
                    completion_tokens=completion_tokens,
                    thoughts_tokens=thoughts_tokens,
                    total_tokens=total_tokens,
                    latency_ms=eff_lat_ms,
                    ttft_ms=ttft_ms,
                    agent_name=agent_name,
                )

        savings_pct = round((savings / gross_cost) * 100, 1) if gross_cost > 0 else 0.0
        clean_lat = round(float(eff_lat_ms), 2) if (eff_lat_ms is not None and eff_lat_ms > 0) else 0.0
        clean_ttft = round(float(ttft_ms), 2) if (ttft_ms is not None and ttft_ms > 0) else 0.0
        out_tps = round(total_output_tokens / (clean_lat / 1000.0), 2) if clean_lat > 0 else 0.0
        tot_tps = round(total_tokens / (clean_lat / 1000.0), 2) if clean_lat > 0 else 0.0
        return {
            "model": model_name,
            "agent": agent_name,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "thoughts_tokens": thoughts_tokens,
            "cached_tokens": cached_tokens,
            "total_tokens": total_tokens,
            "cost_usd": call_cost,
            "gross_cost_usd": gross_cost,
            "savings_usd": savings,
            "savings_pct": savings_pct,
            "is_fallback_rate": is_fallback_rate,
            "latency_ms": clean_lat,
            "llm_latency_ms": clean_lat,
            "ttft_ms": clean_ttft,
            "output_tokens_per_sec": out_tps,
            "total_tokens_per_sec": tot_tps,
        }

    @classmethod
    def record_tool_call(
        cls,
        run_id: str | None,
        tool_name: str,
        count: int = 1,
        task_name: str | None = None,
        custom_cost_usd: float | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        provider: str | None = None,
        latency_ms: float | None = None,
        update_run_latency: bool = True,
    ) -> float:
        """Records fixed or dynamic fees for tools, web search, or grounding calls.
        If both run_id (turn) and session_id (session) are provided, records to both.
        """
        if not cls._enabled:
            return 0.0

        clean_tool = tool_name.strip().lower()
        count = max(0, int(count or 0))
        if custom_cost_usd is not None:
            raw_custom = float(custom_cost_usd)
            safe_custom = max(0.0, raw_custom) if math.isfinite(raw_custom) else 0.0
            disc = cls._registry.get_effective_discount(provider or "custom_tool")
            unit_rate = round(safe_custom * disc, 7)
        else:
            unit_rate = cls._registry.get_tool_fee(clean_tool, provider=provider)

        total_tool_fee = round(unit_rate * count, 7)
        effective_id = run_id or session_id or "default_session"
        is_dual = bool(session_id and session_id != effective_id)

        with cls._lock:
            if effective_id not in cls._active_runs:
                cls._active_runs[effective_id] = cls._create_empty_run(
                    effective_id,
                    scope="turn" if is_dual else "session",
                    session_id=session_id or effective_id,
                )
            cls._apply_tool_to_run(
                cls._active_runs[effective_id],
                count=count,
                total_tool_fee=total_tool_fee,
                task_name=task_name,
                agent_name=agent_name,
                tool_name=clean_tool,
            )
            cls._apply_tool_latency_to_run(
                cls._active_runs[effective_id],
                latency_ms=latency_ms,
                task_name=task_name,
                agent_name=agent_name,
                tool_name=clean_tool,
                update_run_total=update_run_latency,
            )

            if is_dual and session_id:
                if session_id not in cls._active_runs:
                    cls._active_runs[session_id] = cls._create_empty_run(session_id, scope="session", session_id=session_id)
                else:
                    cls._touch_active_run(session_id)
                cls._apply_tool_to_run(
                    cls._active_runs[session_id],
                    count=count,
                    total_tool_fee=total_tool_fee,
                    task_name=task_name,
                    agent_name=agent_name,
                    tool_name=clean_tool,
                )
                cls._apply_tool_latency_to_run(
                    cls._active_runs[session_id],
                    latency_ms=latency_ms,
                    task_name=task_name,
                    agent_name=agent_name,
                    tool_name=clean_tool,
                    update_run_total=update_run_latency,
                )

        return total_tool_fee

    @classmethod
    def record_task_status(
        cls,
        session_id: str,
        run_id: str | None = None,
        status: str = "success",
        error: str | None = None,
    ) -> dict[str, Any]:
        """Records the outcome of a task (success or failure) and logs its efficiency metrics.

        Args:
            session_id: The session ID for the task.
            run_id: Optional turn or invocation ID.
            status: 'success', 'failed', 'error', 'aborted', or 'budget_exceeded'.
            error: Optional error message or failure reason.
        """
        clean_status = status.lower().strip()
        is_failure = clean_status in ("failed", "failure", "error", "aborted", "budget_exceeded")
        target_ids = [session_id]
        if run_id and run_id != session_id:
            target_ids.append(run_id)

        with cls._lock:
            record_info: dict[str, Any] = {}
            for tid in target_ids:
                if tid in cls._active_runs:
                    run = cls._active_runs[tid]
                    run["status"] = clean_status
                    run["is_failure"] = is_failure
                    run["error"] = error
                    # Propagate outcome to agent breakdown entries so standalone sub-agent export rows
                    # carry accurate failure/success state.
                    for a_data in (run.get("breakdown_by_agent") or {}).values():
                        if isinstance(a_data, dict):
                            a_data["status"] = clean_status
                            a_data["is_failure"] = is_failure
                            a_data["error"] = error

            # Build _task_history record from cumulative session_id run first (never clobbered by single-turn run_id)
            primary_run = cls._active_runs.get(session_id) or (
                cls._active_runs.get(run_id) if run_id else None
            )
            if primary_run is not None:
                record_info = {
                    "session_id": session_id,
                    "run_id": run_id,
                    "status": clean_status,
                    "is_failure": is_failure,
                    "error": error,
                    "total_tokens": primary_run.get("total_tokens", 0),
                    "total_cost_usd": primary_run.get("total_cost_usd", 0.0),
                    "llm_calls": primary_run.get("total_calls", 0),
                    "tool_calls": primary_run.get("total_tool_calls", 0),
                    "agent_breakdown": copy.deepcopy(primary_run.get("breakdown_by_agent", {})),
                }

            # If not in active runs, check if already in task history to update
            if not record_info:
                for item in cls._task_history:
                    if item.get("session_id") == session_id:
                        item["status"] = clean_status
                        item["is_failure"] = is_failure
                        item["error"] = error
                        record_info = item
                        break

            if record_info:
                existing = next((item for item in cls._task_history if item.get("session_id") == session_id), None)
                if existing and existing is not record_info:
                    existing.update(record_info)
                elif not existing:
                    while len(cls._task_history) >= cls.MAX_TASK_HISTORY:
                        cls._task_history.pop(0)
                    cls._task_history.append(record_info)

            return record_info


    @classmethod
    def get_task_efficiency_metrics(cls) -> dict[str, Any]:
        """Computes comparative metrics between successful tasks and failed/wasted agent loops."""
        with cls._lock:
            history = list(cls._task_history)

        successes = [t for t in history if not t.get("is_failure", False)]
        failures = [t for t in history if t.get("is_failure", False)]

        success_count = len(successes)
        failed_count = len(failures)
        total_tasks = success_count + failed_count

        success_spend = sum(t.get("total_cost_usd", 0.0) for t in successes)
        wasted_spend = sum(t.get("total_cost_usd", 0.0) for t in failures)
        total_spend = success_spend + wasted_spend

        success_tokens = sum(t.get("total_tokens", 0) for t in successes)
        wasted_tokens = sum(t.get("total_tokens", 0) for t in failures)
        total_tokens = success_tokens + wasted_tokens

        avg_success_spend = (success_spend / success_count) if success_count > 0 else 0.0
        avg_wasted_spend = (wasted_spend / failed_count) if failed_count > 0 else 0.0

        wasted_pct = round((wasted_spend / total_spend * 100), 1) if total_spend > 0 else 0.0

        budget_limit = cls._global_budget.get("session")
        budget_util_pct = round((total_spend / budget_limit * 100), 2) if budget_limit and budget_limit > 0 else None
        wasted_of_budget_limit_pct = round((wasted_spend / budget_limit * 100), 2) if budget_limit and budget_limit > 0 else None

        return {
            "total_tasks": total_tasks,
            "successful_tasks": success_count,
            "failed_tasks": failed_count,
            "total_spend_usd": round(total_spend, 6),
            "successful_spend_usd": round(success_spend, 6),
            "wasted_spend_usd": round(wasted_spend, 6),
            "avg_successful_spend_usd": round(avg_success_spend, 6),
            "avg_wasted_spend_usd": round(avg_wasted_spend, 6),
            "wasted_spend_pct": wasted_pct,
            "budget_limit_usd": budget_limit,
            "budget_utilization_pct": budget_util_pct,
            "wasted_of_budget_limit_pct": wasted_of_budget_limit_pct,
            "total_tokens": total_tokens,
            "successful_tokens": success_tokens,
            "wasted_tokens": wasted_tokens,
            "history": history,
        }

    @classmethod
    def get_summary(
        cls,
        run_id: str | None = None,
        session_id: str | None = None,
        pop: bool = True,
    ) -> dict[str, Any] | None:
        """Retrieves the accumulated summary.

        If both run_id (turn) and session_id are provided:
          Returns a dictionary containing:
            - Top-level: Cumulative session totals (matching Session Summary)
            - 'turn': Metrics for the current turn (matching Call 1 + Call 2)
            - 'session': Cumulative metrics for the session
        """
        if not cls._enabled:
            return None

        effective_turn = run_id
        effective_session = session_id or effective_turn

        with cls._lock:
            turn_run = cls._active_runs.get(effective_turn) if effective_turn else None
            session_run = cls._active_runs.get(effective_session) if effective_session else None

            if not turn_run and not session_run:
                return None

            # Evaluate budget status BEFORE popping from `_active_runs` so `pop=True` preserves accurate budget state
            _, _, budget_status = cls.check_budget(run_id=effective_turn, session_id=effective_session)

            if pop:
                if effective_turn and effective_turn != effective_session:
                    cls._active_runs.pop(effective_turn, None)
                elif effective_turn and session_id is None:
                    cls._active_runs.pop(effective_turn, None)
                elif effective_turn is None and effective_session:
                    cls._active_runs.pop(effective_session, None)

            turn_dict = (
                copy.deepcopy(turn_run)
                if turn_run
                else cls._make_empty_run_dict(effective_turn or "turn", scope="turn", session_id=effective_session)
            )
            session_dict = (
                copy.deepcopy(session_run)
                if session_run
                else copy.deepcopy(turn_dict)
            )

        result = dict(session_dict)
        result["turn"] = turn_dict
        result["session"] = session_dict
        result["status"] = session_dict.get("status", "pending")
        result["is_failure"] = session_dict.get("is_failure", False)
        result["error"] = session_dict.get("error")
        cls._strip_internal_latency_keys(turn_dict)
        cls._strip_internal_latency_keys(session_dict)
        cls._strip_internal_latency_keys(result)

        result["budget"] = budget_status
        result["session"]["budget"] = budget_status
        turn_limit_cfg = cls.get_budget(effective_session).get("turn")
        result["turn"]["budget"] = {
            "limit_usd": turn_limit_cfg,
            "current_cost_usd": turn_dict.get("total_cost_usd", 0.0),
            "exceeded": (
                turn_limit_cfg is not None
                and turn_dict.get("total_cost_usd", 0.0) >= (turn_limit_cfg or 0.0)
            ),
        }

        # Automated FinOps Optimization Advisor (zero-LLM deterministic math)
        if cls._optimization_advisor_enabled:
            from .advisor import generate_optimization_insights

            advisor_res = generate_optimization_insights(session_dict, cls._registry)
            insights = advisor_res["insights"]
            pot_savings = advisor_res["potential_savings_usd"]
            pot_pct = advisor_res["potential_savings_pct"]
        else:
            insights = []
            pot_savings = 0.0
            pot_pct = 0.0

        session_dict["optimization_insights"] = insights
        session_dict["potential_savings_usd"] = pot_savings
        session_dict["potential_savings_pct"] = pot_pct
        result["optimization_insights"] = insights
        result["potential_savings_usd"] = pot_savings
        result["potential_savings_pct"] = pot_pct
        result["recommendations"] = [item["message"] for item in insights]

        return result

    @classmethod
    def print_summary(
        cls,
        run_id: str | None = None,
        session_id: str | None = None,
        pop: bool = False,
    ) -> None:
        """Prints a beautiful Rich or Unicode summary box to stdout."""
        from .display import print_summary as _print_summary

        summary = cls.get_summary(run_id=run_id, session_id=session_id, pop=pop)
        _print_summary(summary)

    @classmethod
    def format_summary_box(
        cls,
        run_id: str | None = None,
        session_id: str | None = None,
        pop: bool = False,
    ) -> str:
        """Formats the summary as a string box (Rich ANSI or Unicode plain text)."""
        from .display import format_summary_box as _format_summary_box

        summary = cls.get_summary(run_id=run_id, session_id=session_id, pop=pop)
        if not summary:
            return ""
        return _format_summary_box(summary)

    @classmethod
    @contextlib.contextmanager
    def track_run(cls, run_id: str) -> Generator[dict[str, Any], None, None]:
        """Convenience context manager for wrapping a code block or request."""
        cls.start_run(run_id)
        try:
            yield cls._active_runs.get(run_id, {})
        except Exception as e:
            err_status = "budget_exceeded" if isinstance(e, BudgetExceededError) else "error"
            err_msg = str(e) if isinstance(e, BudgetExceededError) else f"{type(e).__name__}: {e}"
            cls.record_task_status(
                session_id=run_id,
                run_id=run_id,
                status=err_status,
                error=err_msg,
            )
            raise
        else:
            with cls._lock:
                cur_status = cls._active_runs.get(run_id, {}).get("status", "pending")
            if cur_status == "pending":
                cls.record_task_status(
                    session_id=run_id,
                    run_id=run_id,
                    status="success",
                )
        finally:
            cls.record_turn_latency(run_id=run_id)
