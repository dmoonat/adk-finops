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

"""Google Agent Development Kit (ADK) Native FinOps Plugin.

Hooks directly into the Google ADK BasePlugin lifecycle to transparently track:
1. LLM Generation: Prompt tokens, completion tokens, thoughts tokens, cached tokens, and USD cost.
2. Grounding Fees: Actual Vertex AI Grounding and Google Search Grounding fees.
3. Dual Scopes: Real-time turn-level and cumulative session-level tracking.
4. Session Telemetry: Saves metrics into native ADK session state (Web UI) and terminal stdout.
"""

from __future__ import annotations

import contextvars
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

try:
    from google.adk.agents import BaseAgent
    from google.adk.agents.invocation_context import InvocationContext
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse
    from google.adk.plugins import BasePlugin
    try:
        from google.adk.agents.callback_context import CallbackContext
    except ImportError:
        from google.adk.plugins.base_plugin import CallbackContext
    from google.adk.tools import BaseTool
    from google.adk.tools.tool_context import ToolContext
    from google.genai import types
except ImportError:
    BaseAgent = Any  # type: ignore[misc,assignment]
    InvocationContext = Any  # type: ignore[misc,assignment]
    LlmRequest = Any  # type: ignore[misc,assignment]
    CallbackContext = Any  # type: ignore[misc,assignment]
    ToolContext = Any  # type: ignore[misc,assignment]

    class LlmResponse:  # type: ignore[no-redef]
        """Fallback shim when google-adk is not installed."""

        def __init__(self, content: Any = None, **kwargs: Any) -> None:
            self.content = content
            for k, v in kwargs.items():
                setattr(self, k, v)

    class BasePlugin:  # type: ignore[no-redef]
        """Fallback shim when google-adk is not installed."""

        def __init__(self, name: str = "finops_cost_tracker") -> None:
            self.name = name

    class BaseTool:  # type: ignore[no-redef]
        """Fallback shim when google-adk is not installed."""

    class _FallbackTypes:
        class Part(dict):
            def __init__(self, text: str = "") -> None:
                super().__init__(text=text)
                self.text = text

            @classmethod
            def from_text(cls, *, text: str) -> "_FallbackTypes.Part":
                return cls(text=text)

        class Content:
            def __init__(
                self,
                parts: list[Any] | None = None,
                role: str | None = None,
            ) -> None:
                self.parts = parts or []
                self.role = role

    types = _FallbackTypes()  # type: ignore[assignment]

from .estimator import estimate_request_tokens
from .tracker import BudgetExceededError, CostTracker

logger = logging.getLogger("adk_finops.plugin")


class FinOpsCostPlugin(BasePlugin):
    """Native Google ADK Plugin that intercepts model calls and tool executions

    to track tokens, context caching, thinking tokens, and grounding fees,
    with built-in budget guardrails and circuit breakers.
    """

    def __init__(
        self,
        name: str = "finops_cost_tracker",
        default_model: str = "gemini-2.5-flash",
        rate_card_path: str | Path | None = None,
        rate_card: dict[str, Any] | None = None,
        sync_remote_rates: bool = False,
        remote_rate_card_url: str | None = None,
        remote_cache_ttl_seconds: int | None = None,
        discount_percent: float | None = None,
        region: str | None = None,
        effective_date: str | None = None,
        budget_limit_usd: float | None = None,
        turn_budget_limit_usd: float | None = None,
        agent_budgets: dict[str, float] | None = None,
        max_prompt_tokens: int | None = None,
        preflight_budget_guard: bool = True,
        on_budget_exceeded: str = "halt",  # "halt", "warn", or "downgrade"
        fallback_model: str = "gemini-2.5-flash",
        render_terminal_box: bool = True,
        enable_optimization_advisor: bool = True,
        bigquery_table: str | None = None,
        bigquery_export_scope: str = "session",  # "session", "turn", or "both"
        bigquery_tags: dict[str, Any] | None = None,
        bigquery_auto_create_table: bool = True,
        jsonl_path: str | Path | None = None,
        csv_path: str | Path | None = None,
        enable_otel: bool = False,
        otlp_endpoint: str | None = None,
        enable_dashboard: bool = False,
        dashboard_port: int = 8088,
        dashboard_endpoint: str | None = None,
        dashboard_api_key: str | None = None,
        exporters: list[Any] | None = None,
        export_scope: str | None = None,
        export_tags: dict[str, Any] | None = None,
        tool_rates: dict[str, float] | None = None,
        token_profiles: dict[str, dict[str, Any]] | None = None,
        token_profiles_path: str | Path | None = None,
    ):
        super().__init__(name=name)
        try:
            import certifi

            os.environ.setdefault("SSL_CERT_FILE", certifi.where())
            os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
        except ImportError:
            pass
        self.default_model = default_model
        self.budget_limit_usd = budget_limit_usd
        self.turn_budget_limit_usd = turn_budget_limit_usd
        self.agent_budgets = agent_budgets
        env_max_tok = os.getenv("ADK_FINOPS_MAX_PROMPT_TOKENS", "").strip()
        if max_prompt_tokens is not None:
            self.max_prompt_tokens: int | None = int(max_prompt_tokens)
        elif env_max_tok.isdigit():
            self.max_prompt_tokens = int(env_max_tok)
        else:
            self.max_prompt_tokens = None

        env_preflight = os.getenv("ADK_FINOPS_PREFLIGHT_GUARD", "").strip().lower()
        if env_preflight in ("0", "false", "no", "off"):
            self.preflight_budget_guard = False
        elif env_preflight in ("1", "true", "yes", "on"):
            self.preflight_budget_guard = True
        else:
            self.preflight_budget_guard = bool(preflight_budget_guard)

        self.on_budget_exceeded = on_budget_exceeded.lower()
        self.fallback_model = fallback_model
        self.render_terminal_box = render_terminal_box
        self.tool_rates: dict[str, float] = {}
        if tool_rates:
            for t_name, t_fee in tool_rates.items():
                clean_t = t_name.strip().lower()
                self.tool_rates[clean_t] = float(t_fee)
                CostTracker.register_tool_rate(clean_t, float(t_fee))
        if token_profiles_path:
            CostTracker.load_token_profiles_file(token_profiles_path)
        if token_profiles:
            for p_key, p_cfg in token_profiles.items():
                if isinstance(p_cfg, dict):
                    CostTracker.register_token_profile(p_key, p_cfg, merge=True)
        env_advisor = os.getenv("ADK_FINOPS_OPTIMIZATION_ADVISOR", "").strip().lower()
        if env_advisor in ("0", "false", "no", "off"):
            self.enable_optimization_advisor = False
        elif env_advisor in ("1", "true", "yes", "on"):
            self.enable_optimization_advisor = True
        else:
            self.enable_optimization_advisor = bool(enable_optimization_advisor)
        CostTracker.set_optimization_advisor_enabled(self.enable_optimization_advisor)
        self.bigquery_table = bigquery_table or os.getenv("ADK_FINOPS_BIGQUERY_TABLE")
        self.export_scope = (export_scope or bigquery_export_scope).lower()
        self.export_tags = export_tags if export_tags is not None else bigquery_tags
        # Backward-compatible attribute aliases
        self.bigquery_export_scope = self.export_scope
        self.bigquery_tags = self.export_tags
        self.bigquery_auto_create_table = bigquery_auto_create_table
        self.bq_exporter = None
        self.exporters: list[Any] = list(exporters) if exporters else []
        self._exported_sessions: dict[Any, bool] = {}
        self._last_partial_usage: dict[str, tuple[Any, str | None]] = {}
        self._last_partial_grounding: dict[str, tuple[Any, Any, str | None]] = {}
        self._model_start_ns: dict[str, int] = {}
        self._model_ttft_ms: dict[str, float] = {}
        self._tool_start_ns: dict[str, list[int]] = {}
        self._run_start_ns: dict[str, int] = {}
        self._downgraded_sessions: dict[str, str] = {}
        self._downgraded_turns: dict[str, str] = {}
        self._downgraded_agents: dict[str, str] = {}
        self._charged_error_tools: dict[str, bool] = {}
        self._server_grounded_turns: dict[str, int] = {}
        self._billed_propagated_grounding: dict[str, set[Any]] = {}
        self._invocation_scopes: dict[str, tuple[str, str, str | None]] = {}
        self._nested_scope_var: contextvars.ContextVar[tuple[str, str, str | None] | None] = contextvars.ContextVar(
            f"adk_finops_nested_scope_{id(self)}",
            default=None,
        )
        self._nested_scope_tokens: dict[str, list[contextvars.Token[tuple[str, str, str | None] | None]]] = {}

        if self.bigquery_table:
            from .exporters.bigquery import BigQueryExporter

            self.bq_exporter = BigQueryExporter(
                table_id=self.bigquery_table,
                auto_create_table=self.bigquery_auto_create_table,
            )
            self.exporters.append(self.bq_exporter)

        resolved_jsonl = jsonl_path or os.getenv("ADK_FINOPS_JSONL_PATH")
        if resolved_jsonl:
            from .exporters.local import JSONLExporter

            self.exporters.append(JSONLExporter(file_path=resolved_jsonl))

        resolved_csv = csv_path or os.getenv("ADK_FINOPS_CSV_PATH")
        if resolved_csv:
            from .exporters.local import CSVExporter

            self.exporters.append(CSVExporter(file_path=resolved_csv))

        resolved_http = dashboard_endpoint or os.getenv("ADK_FINOPS_DASHBOARD_ENDPOINT")
        if resolved_http:
            from .exporters.local import HTTPExporter

            self.exporters.append(HTTPExporter(endpoint=resolved_http, api_key=dashboard_api_key))

        env_otel = os.getenv("ADK_FINOPS_ENABLE_OTEL", "").strip().lower() in ("1", "true", "yes")
        resolved_otlp = otlp_endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("PHOENIX_COLLECTOR_ENDPOINT")
        if enable_otel or env_otel or resolved_otlp:
            from .exporters.otel import OpenTelemetryExporter

            self.exporters.append(OpenTelemetryExporter(otlp_endpoint=otlp_endpoint))

        env_dash = os.getenv("ADK_FINOPS_ENABLE_DASHBOARD", "").strip().lower() in ("1", "true", "yes")
        self.dashboard_url: str | None = None
        if enable_dashboard or env_dash:
            from .dashboard import start_background_dashboard

            local_path = resolved_jsonl or resolved_csv
            if local_path:
                log_dir: str | Path = (
                    Path(local_path).parent if Path(local_path).suffix else local_path
                )
            else:
                log_dir = "logs"
            self.dashboard_url = start_background_dashboard(
                port=dashboard_port,
                log_dir=log_dir,
                bigquery_table=self.bigquery_table,
                api_key=dashboard_api_key,
            )

        # Configure budgets in CostTracker if specified
        if (
            budget_limit_usd is not None
            or turn_budget_limit_usd is not None
            or agent_budgets is not None
            or self.max_prompt_tokens is not None
        ):
            CostTracker.set_budget(
                session_limit_usd=budget_limit_usd,
                turn_limit_usd=turn_budget_limit_usd,
                agent_limits_usd=agent_budgets,
                max_prompt_tokens=self.max_prompt_tokens,
            )

        # Apply custom rate card configuration & region auto-detection (only override region if explicitly given)
        if region is not None:
            CostTracker.set_region(region)
        if effective_date is not None:
            CostTracker.set_effective_date(effective_date)

        env_sync_rates = os.getenv("ADK_FINOPS_SYNC_REMOTE_RATES", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        env_remote_url = os.getenv("ADK_FINOPS_REMOTE_RATE_CARD_URL", "").strip()
        if sync_remote_rates or env_sync_rates or remote_rate_card_url or env_remote_url:
            CostTracker.sync_remote_rate_card(
                url=remote_rate_card_url or (env_remote_url if env_remote_url else None),
                cache_ttl_seconds=remote_cache_ttl_seconds,
            )

        if rate_card_path:
            if str(rate_card_path).startswith(("http://", "https://")):
                CostTracker.load_rate_card_url(str(rate_card_path))
            else:
                CostTracker.load_rate_card_file(str(rate_card_path))
        if rate_card:
            CostTracker.get_registry().load_from_dict(rate_card)

        if discount_percent is not None:
            CostTracker.set_discount(discount_percent)

    @staticmethod
    def _unwrap_invocation_context(ctx: Any) -> Any:
        """Unwraps the underlying ADK `InvocationContext` from `CallbackContext` / `ToolContext` if present."""
        if ctx is None:
            return None
        for attr in ("_invocation_context", "invocation_context"):
            inner = getattr(ctx, attr, None)
            if inner is not None and type(inner).__name__ not in ("MagicMock", "Mock", "AsyncMock"):
                return inner
        return ctx

    @classmethod
    def _extract_parent_invocation_id(cls, ctx: Any) -> str | None:
        """Extracts `_parent_invocation_id` set by ADK `AgentTool` nested runners when `include_plugins=True`."""
        for candidate in (cls._unwrap_invocation_context(ctx), ctx):
            if candidate is None:
                continue
            for attr in ("_parent_invocation_id", "parent_invocation_id"):
                val = getattr(candidate, attr, None)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        return None

    @staticmethod
    def _extract_raw_ids(ctx: Any) -> tuple[str, str]:
        """Extracts raw (invocation_id, session_id) directly from `ctx` without parent-invocation remapping."""
        session_id = None
        sess_obj = getattr(ctx, "session", None)
        if sess_obj is not None and getattr(sess_obj, "id", None) is not None:
            session_id = str(sess_obj.id)
        else:
            inv_ctx = getattr(ctx, "invocation_context", None) or getattr(ctx, "_invocation_context", None)
            inv_sess = getattr(inv_ctx, "session", None) if inv_ctx is not None else None
            if inv_sess is not None and getattr(inv_sess, "id", None) is not None:
                session_id = str(inv_sess.id)

        raw_turn = getattr(ctx, "invocation_id", None)
        if raw_turn is None:
            inv_ctx = getattr(ctx, "invocation_context", None) or getattr(ctx, "_invocation_context", None)
            raw_turn = getattr(inv_ctx, "invocation_id", None) if inv_ctx is not None else None
        turn_id = str(raw_turn) if raw_turn is not None else (session_id or "default_turn")
        session_id = session_id or turn_id
        return turn_id, session_id

    def _extract_ids(self, ctx: Any) -> tuple[str, str]:
        """Extracts (turn_id, session_id), unifying nested `AgentTool` invocations into the caller's turn and session."""
        raw_turn, raw_sess = self._extract_raw_ids(ctx)
        parent_inv_id = self._extract_parent_invocation_id(ctx)
        if parent_inv_id:
            parent_scope = self._invocation_scopes.get(parent_inv_id)
            if parent_scope is not None:
                if raw_turn != parent_scope[0]:
                    self._record_bounded_ts(self._invocation_scopes, raw_turn, parent_scope)
                return parent_scope[0], parent_scope[1]
            active_nested = self._nested_scope_var.get()
            if active_nested is not None:
                if raw_turn != active_nested[0]:
                    self._record_bounded_ts(self._invocation_scopes, raw_turn, active_nested)
                return active_nested[0], active_nested[1]
            return parent_inv_id, raw_sess

        existing_scope = self._invocation_scopes.get(raw_turn)
        if existing_scope is not None and (existing_scope[0], existing_scope[1]) != (raw_turn, raw_sess):
            # `raw_turn` was previously bound as a nested child invocation
            if raw_turn != existing_scope[0]:
                return existing_scope[0], existing_scope[1]

        active_nested = self._nested_scope_var.get()
        if active_nested is not None and (raw_turn != active_nested[0] or raw_sess != active_nested[1]):
            if raw_turn != active_nested[0]:
                self._record_bounded_ts(self._invocation_scopes, raw_turn, active_nested)
            return active_nested[0], active_nested[1]

        return raw_turn, raw_sess

    def _is_nested_invocation(self, ctx: Any) -> bool:
        """Returns True if `ctx` belongs to a nested `AgentTool` child Runner rather than the top-level run."""
        if self._extract_parent_invocation_id(ctx) is not None:
            return True
        raw_turn, raw_sess = self._extract_raw_ids(ctx)
        eff_turn, eff_sess = self._extract_ids(ctx)
        return (eff_turn, eff_sess) != (raw_turn, raw_sess)

    @staticmethod
    def _is_agent_tool(tool: Any) -> bool:
        """Returns True if `tool` is an ADK `AgentTool` (e.g. `GoogleSearchAgentTool`) wrapping a sub-agent."""
        if tool is None or type(tool).__name__ in ("MagicMock", "Mock", "AsyncMock"):
            return False
        for cls in getattr(tool.__class__, "__mro__", ()):
            cls_name = getattr(cls, "__name__", "").lower()
            cls_mod = getattr(cls, "__module__", "").lower()
            if cls_name in (
                "agenttool",
                "googlesearchagenttool",
                "_singleturnagenttool",
                "_taskagenttool",
            ) or cls_mod.endswith((".agent_tool", ".google_search_agent_tool")):
                return True
        wrapped_agent = getattr(tool, "agent", None)
        if (
            wrapped_agent is not None
            and type(wrapped_agent).__name__ not in ("MagicMock", "Mock", "AsyncMock")
            and isinstance(getattr(wrapped_agent, "name", None), str)
            and hasattr(tool, "include_plugins")
        ):
            return True
        return False

    @classmethod
    def _is_delegating_agent_tool(cls, tool: Any) -> bool:
        """Returns True when `tool` is an `AgentTool` that propagates parent plugins (`include_plugins=True`)."""
        if not cls._is_agent_tool(tool):
            return False
        inc = getattr(tool, "include_plugins", True)
        if type(inc).__name__ in ("MagicMock", "Mock", "AsyncMock"):
            return True
        return bool(inc)

    def _register_agent_tree(
        self,
        agent: Any,
        root_name: str | None = None,
        parent_name: str | None = None,
        _visited: set[int] | None = None,
    ) -> str | None:
        """Recursively discovers and registers ADK root -> sub-agent (and `AgentTool`) hierarchy."""
        if agent is None:
            return root_name
        seen = _visited if _visited is not None else set()
        obj_id = id(agent)
        if obj_id in seen:
            return root_name
        seen.add(obj_id)

        name = getattr(agent, "name", None)
        if not isinstance(name, str) or not name:
            return root_name

        actual_root = root_name
        root_obj = getattr(agent, "root_agent", None)
        if root_obj is not None and isinstance(getattr(root_obj, "name", None), str):
            actual_root = getattr(root_obj, "name")
        if actual_root is None:
            actual_root = name

        actual_parent = parent_name
        parent_obj = getattr(agent, "parent_agent", None)
        if parent_obj is not None and isinstance(getattr(parent_obj, "name", None), str):
            actual_parent = getattr(parent_obj, "name")

        CostTracker.register_agent_hierarchy(
            agent_name=name,
            parent_agent_name=actual_parent if actual_parent != name else None,
            root_agent_name=actual_root,
        )
        for sub in getattr(agent, "sub_agents", None) or []:
            self._register_agent_tree(sub, root_name=actual_root, parent_name=name, _visited=seen)
        for tool_item in getattr(agent, "tools", None) or []:
            if self._is_agent_tool(tool_item):
                wrapped = getattr(tool_item, "agent", None)
                if wrapped is not None:
                    self._register_agent_tree(wrapped, root_name=actual_root, parent_name=name, _visited=seen)
        return actual_root

    def _resolve_root_agent_name(self, ctx: Any) -> str | None:
        """Resolves any known root agent name for `ctx` (including parent `AgentTool` caller)."""
        parent_inv_id = self._extract_parent_invocation_id(ctx)
        if parent_inv_id and parent_inv_id in self._invocation_scopes:
            return self._invocation_scopes[parent_inv_id][2]
        active_nested = self._nested_scope_var.get()
        if active_nested is not None and active_nested[2]:
            return active_nested[2]
        raw_turn, _ = self._extract_raw_ids(ctx)
        if raw_turn in self._invocation_scopes:
            return self._invocation_scopes[raw_turn][2]
        return None

    def _extract_agent_name(self, ctx: Any) -> str:
        """Extracts the agent name and registers any discoverable agent hierarchy from context."""
        inherited_root = self._resolve_root_agent_name(ctx)
        agent_obj = getattr(ctx, "agent", None)
        if agent_obj is not None:
            self._register_agent_tree(agent_obj, root_name=inherited_root, parent_name=inherited_root)

        inv_ctx = getattr(ctx, "invocation_context", None) or getattr(ctx, "_invocation_context", None)
        if inv_ctx is not None and getattr(inv_ctx, "agent", None) is not None:
            self._register_agent_tree(
                getattr(inv_ctx, "agent", None),
                root_name=inherited_root,
                parent_name=inherited_root,
            )

        agent_name = getattr(ctx, "agent_name", None)
        if isinstance(agent_name, str) and agent_name:
            return agent_name

        if agent_obj is not None:
            name = getattr(agent_obj, "name", None)
            if isinstance(name, str) and name:
                return name

        if inv_ctx is not None:
            agent = getattr(inv_ctx, "agent", None)
            if agent is not None:
                name = getattr(agent, "name", None)
                if isinstance(name, str) and name:
                    return name

        return "root_agent"

    @staticmethod
    def _record_bounded_ts(store: dict[str, Any], key: str, value: Any, max_size: int = 5_000) -> None:
        """Inserts a timestamp/value into a bounded dictionary to prevent memory leaks."""
        while len(store) >= max_size and key not in store:
            oldest = next(iter(store))
            store.pop(oldest, None)
        store[key] = value

    def _tool_timing_key(self, turn_id: str, agent_name: str, tool_name: str, tool_context: Any = None) -> str:
        clean_tool = (tool_name or "tool").strip().lower()
        call_id = getattr(tool_context, "function_call_id", None) if tool_context is not None else None
        if isinstance(call_id, str) and call_id.strip():
            return f"{turn_id}:{agent_name}:{clean_tool}:{call_id.strip()}"
        return f"{turn_id}:{agent_name}:{clean_tool}"

    def _pop_tool_elapsed_ms(
        self,
        turn_id: str,
        agent_name: str,
        tool_name: str,
        tool_context: Any = None,
    ) -> float | None:
        """Pops the tool start timestamp and returns elapsed tool execution latency in milliseconds."""
        t_key = self._tool_timing_key(turn_id, agent_name, tool_name, tool_context)
        stack = self._tool_start_ns.get(t_key)
        if not stack and ":" in t_key:
            # Fallback to base key if function_call_id differed between before/after
            base_key = f"{turn_id}:{agent_name}:{(tool_name or 'tool').strip().lower()}"
            stack = self._tool_start_ns.get(base_key)
            t_key = base_key
        if not stack:
            return None
        start_ns = stack.pop(0)
        if not stack:
            self._tool_start_ns.pop(t_key, None)
        return round(max(0.0, (time.perf_counter_ns() - int(start_ns)) / 1_000_000.0), 2)

    def _classify_paid_tool(self, tool: Any) -> tuple[str | None, float | None, str | None]:
        """Resolves (tool_type, estimated_static_fee_usd, provider) if `tool` is billable or grounding."""
        from .billable import extract_billable_spec
        from .rate_card import _GOOGLE_GROUNDING_TOOLS

        tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", "tool")
        clean_name = (tool_name if isinstance(tool_name, str) else "tool").strip().lower()
        tool_class_name = tool.__class__.__name__.lower()
        tool_module = getattr(tool.__class__, "__module__", "").lower()
        reg = CostTracker.get_registry()

        billable_spec = extract_billable_spec(tool)
        if billable_spec is not None:
            t_type = (billable_spec.tool_name or clean_name).strip().lower()
            return t_type, float(billable_spec.fee or 0.0), billable_spec.provider
        if clean_name in self.tool_rates:
            return clean_name, self.tool_rates[clean_name], None
        # Skip delegating `AgentTool` wrappers (`GoogleSearchAgentTool`, etc. with `include_plugins=True`)
        # because `FinOpsCostPlugin` already intercepts and bills the wrapped sub-agent's own LLM calls,
        # server-side `grounding_metadata` queries, and inner tools directly.
        if self._is_delegating_agent_tool(tool):
            if clean_name in reg.registered_tools and clean_name not in _GOOGLE_GROUNDING_TOOLS:
                return clean_name, reg.get_tool_fee(clean_name), None
            return None, None, None
        if "mcp" in tool_module or "mcp" in tool_class_name:
            if clean_name in reg.registered_tools and clean_name not in _GOOGLE_GROUNDING_TOOLS:
                return clean_name, reg.get_tool_fee(clean_name), None
            return None, None, None
        if (
            "enterprise_web_search" in clean_name
            or "web_grounding_enterprise" in clean_name
            or "enterprisewebsearch" in tool_class_name
            or hasattr(tool, "enterprise_web_search")
        ):
            return "web_grounding_enterprise", reg.get_tool_fee("web_grounding_enterprise", provider="google"), "google"
        if (
            "google_maps" in clean_name
            or "maps_grounding" in clean_name
            or "googlemaps" in tool_class_name
            or hasattr(tool, "google_maps")
        ):
            return "google_maps_grounding", reg.get_tool_fee("google_maps_grounding", provider="google"), "google"
        if (
            "google_search" in clean_name
            or "googlesearch" in tool_class_name
            or hasattr(tool, "google_search")
        ):
            return "vertex_grounding_google_search", reg.get_tool_fee("vertex_grounding_google_search", provider="google"), "google"
        if (
            any(k in clean_name for k in ("vertex_search", "vertex_ai_search", "vertex_grounding"))
            or any(k in tool_class_name for k in ("vertexsearch", "vertexaisearch", "groundingtool"))
            or hasattr(tool, "vertex_ai_search")
            or hasattr(tool, "data_store_id")
        ):
            return "vertex_grounding_private", reg.get_tool_fee("vertex_grounding_private", provider="google"), "google"
        if clean_name in reg.registered_tools:
            return clean_name, reg.get_tool_fee(clean_name), None
        return None, None, None

    def _push_nested_agent_tool_scope(
        self,
        t_key: str,
        turn_id: str,
        session_id: str,
        root_name: str | None,
    ) -> None:
        token = self._nested_scope_var.set((turn_id, session_id, root_name))
        if t_key in self._nested_scope_tokens:
            self._nested_scope_tokens[t_key].append(token)
        else:
            self._record_bounded_ts(self._nested_scope_tokens, t_key, [token])

    def _pop_nested_agent_tool_scope(
        self,
        turn_id: str,
        agent_name: str,
        tool_name: str,
        tool_context: Any = None,
    ) -> None:
        t_key = self._tool_timing_key(turn_id, agent_name, tool_name, tool_context)
        stack = self._nested_scope_tokens.get(t_key)
        if not stack and ":" in t_key:
            base_key = f"{turn_id}:{agent_name}:{(tool_name or 'tool').strip().lower()}"
            stack = self._nested_scope_tokens.get(base_key)
            t_key = base_key
        if not stack:
            return
        token = stack.pop()
        if not stack:
            self._nested_scope_tokens.pop(t_key, None)
        try:
            self._nested_scope_var.reset(token)
        except ValueError:
            # Context mismatch across async task boundaries is harmless; outer Context copy stays clean
            self._nested_scope_var.set(None)

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Records tool start timestamp and enforces pre-tool budget guardrails on paid tools."""
        turn_id, session_id = self._extract_ids(tool_context)
        agent_name = self._extract_agent_name(tool_context)
        tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", "tool")
        t_key = self._tool_timing_key(turn_id, agent_name, str(tool_name), tool_context)
        if t_key in self._tool_start_ns:
            self._tool_start_ns[t_key].append(time.perf_counter_ns())
        else:
            self._record_bounded_ts(self._tool_start_ns, t_key, [time.perf_counter_ns()])

        is_delegating_agent = self._is_delegating_agent_tool(tool)
        if is_delegating_agent:
            root_name = self._resolve_root_agent_name(tool_context) or agent_name
            wrapped_agent = getattr(tool, "agent", None)
            if wrapped_agent is not None:
                self._register_agent_tree(wrapped_agent, root_name=root_name, parent_name=agent_name)
            self._push_nested_agent_tool_scope(t_key, turn_id, session_id, root_name)

        if self.on_budget_exceeded == "halt":
            paid_type, est_fee, _ = self._classify_paid_tool(tool)
            if paid_type is not None:
                is_exceeded, reason, status = CostTracker.check_budget(
                    run_id=turn_id, session_id=session_id, agent_name=agent_name
                )
                if not is_exceeded and est_fee and est_fee > 0:
                    lim = status.get("budget_limit_usd")
                    cur = status.get("current_cost_usd", 0.0)
                    if lim is not None and (cur + est_fee) > lim:
                        is_exceeded = True
                        reason = (
                            f"Pre-tool budget limit of ${lim:.4f} would be exceeded by '{tool_name}' "
                            f"(current: ${cur:.4f} + tool fee: ${est_fee:.4f})"
                        )
                if is_exceeded:
                    if is_delegating_agent:
                        self._pop_nested_agent_tool_scope(turn_id, agent_name, str(tool_name), tool_context)
                    self._pop_tool_elapsed_ms(turn_id, agent_name, str(tool_name), tool_context)
                    CostTracker.record_task_status(
                        session_id=session_id,
                        run_id=turn_id,
                        status="budget_exceeded",
                        error=reason,
                    )
                    halt_msg = f"🛑 [FinOps Budget Guard] Paid tool '{tool_name}' blocked: {reason}"
                    print(halt_msg, flush=True)
                    logger.warning(halt_msg)
                    return {"status": "error", "error": halt_msg}
        return None

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
        """Initializes a FinOps tracking run and evaluates budget guardrails."""
        for exporter in self.exporters:
            if hasattr(exporter, "ensure_provider_ready"):
                exporter.ensure_provider_ready()

        is_nested = self._is_nested_invocation(invocation_context)
        raw_turn, _ = self._extract_raw_ids(invocation_context)
        turn_id, session_id = self._extract_ids(invocation_context)
        inherited_root = self._resolve_root_agent_name(invocation_context) if is_nested else None
        root_name = self._register_agent_tree(
            getattr(invocation_context, "agent", None),
            root_name=inherited_root,
            parent_name=inherited_root,
        )
        self._record_bounded_ts(self._invocation_scopes, raw_turn, (turn_id, session_id, root_name))

        if not is_nested:
            CostTracker.start_turn(turn_id=turn_id, session_id=session_id, root_agent_name=root_name)
            self._record_bounded_ts(self._run_start_ns, turn_id, time.perf_counter_ns())
            msg = f"[FinOps] Initialized cost tracking: turn={turn_id[:8]} session={session_id[:8]}"
            print(msg, flush=True)
            logger.info(msg)

        # Pre-flight Budget Guard check: Halt or downgrade if session is already over budget
        is_exceeded, reason, status = CostTracker.check_budget(run_id=turn_id, session_id=session_id)
        if is_exceeded:
            if self.on_budget_exceeded == "halt":
                self._run_start_ns.pop(turn_id, None)
                CostTracker.record_task_status(
                    session_id=session_id,
                    run_id=turn_id,
                    status="budget_exceeded",
                    error=reason,
                )
                halt_msg = f"⚠️ [FinOps Budget Guard] Turn blocked: {reason}."
                print(halt_msg, flush=True)
                logger.warning(halt_msg)
                return types.Content(
                    parts=[
                        types.Part.from_text(
                            text=f"⚠️ {reason}. Turn was halted to prevent unexpected charges."
                        )
                    ]
                )
            elif self.on_budget_exceeded == "downgrade":
                if self.fallback_model:
                    self._record_downgrade(status.get("scope"), turn_id, session_id, status.get("agent_name"))
                    msg = f"⚠️ [FinOps Budget Guard] Downgraded turn requests to {self.fallback_model} (agent singleton preserved): {reason}."
                    print(msg, flush=True)
                    logger.warning(msg)
            else:  # "warn"
                msg = f"⚠️ [FinOps Budget Guard] Warning: {reason}."
                print(msg, flush=True)
                logger.warning(msg)

        return None

    def _record_downgrade(
        self,
        scope: str | None,
        turn_id: str,
        session_id: str,
        agent_name: str | None = None,
    ) -> None:
        """Records a model downgrade scoped strictly to the breached budget boundary (agent, session, or turn)."""
        if not self.fallback_model:
            return
        if scope == "agent" and agent_name:
            self._record_bounded_ts(self._downgraded_agents, f"{session_id}:{agent_name}", self.fallback_model)
        elif scope == "session":
            self._record_bounded_ts(self._downgraded_sessions, session_id, self.fallback_model)
            self._record_bounded_ts(self._downgraded_turns, turn_id, self.fallback_model)
        else:
            self._record_bounded_ts(self._downgraded_turns, turn_id, self.fallback_model)

    def _lookup_active_downgrade(
        self,
        turn_id: str,
        session_id: str,
        agent_name: str | None = None,
    ) -> str | None:
        """Resolves any active downgrade model for `(turn_id, session_id, agent_name)`."""
        return (
            self._downgraded_turns.get(turn_id)
            or self._downgraded_sessions.get(session_id)
            or (self._downgraded_agents.get(f"{session_id}:{agent_name}") if agent_name else None)
        )

    def _clear_turn_ephemeral_state(self, turn_id: str) -> None:
        """Cleans up turn-scoped downgrade and server-side grounding deduplication entries at turn end."""
        self._downgraded_turns.pop(turn_id, None)
        self._billed_propagated_grounding.pop(turn_id, None)
        prefix = f"{turn_id}:"
        for k in [k for k in list(self._server_grounded_turns.keys()) if k.startswith(prefix)]:
            self._server_grounded_turns.pop(k, None)
        for sk in [
            sk
            for sk, sval in list(self._invocation_scopes.items())
            if sk == turn_id or (isinstance(sval, tuple) and sval and sval[0] == turn_id)
        ]:
            self._invocation_scopes.pop(sk, None)

    def _resolve_agent_configured_model(self, ctx: Any) -> str | None:
        """Extracts a string model identifier from `ctx.agent.model` (including LiteLlm(.model) wrappers)."""
        agent_obj = getattr(ctx, "agent", None)
        if agent_obj is None:
            inv_ctx = getattr(ctx, "invocation_context", None) or getattr(ctx, "_invocation_context", None)
            agent_obj = getattr(inv_ctx, "agent", None) if inv_ctx is not None else None
        raw_model = getattr(agent_obj, "model", None) if agent_obj is not None else None
        if isinstance(raw_model, str) and raw_model.strip():
            return raw_model.strip()
        wrapped_model = getattr(raw_model, "model", None) if raw_model is not None else None
        if isinstance(wrapped_model, str) and wrapped_model.strip():
            return wrapped_model.strip()
        return None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        """Pre-flight budget guard that estimates input tokens and USD cost BEFORE the LLM network call.

        Blocks massive prompts (e.g., >200K tokens) or projected budget breaches at $0.00 cloud cost
        by returning an early LlmResponse ("halt") or downgrading llm_request.model in-place ("downgrade").
        """
        raw_turn, _ = self._extract_raw_ids(callback_context)
        turn_id, session_id = self._extract_ids(callback_context)
        agent_name = self._extract_agent_name(callback_context)
        m_key = f"{raw_turn}:{agent_name}"
        self._record_bounded_ts(self._model_start_ns, m_key, time.perf_counter_ns())
        self._model_ttft_ms.pop(m_key, None)
        self._last_partial_usage.pop(m_key, None)
        self._last_partial_grounding.pop(m_key, None)

        active_downgrade = self._lookup_active_downgrade(turn_id, session_id, agent_name)
        if active_downgrade and hasattr(llm_request, "model"):
            llm_request.model = active_downgrade

        if not self.preflight_budget_guard:
            return None

        req_model = getattr(llm_request, "model", None)
        target_model = (
            (req_model if isinstance(req_model, str) and req_model.strip() else None)
            or self._resolve_agent_configured_model(callback_context)
            or self.default_model
        )

        est = estimate_request_tokens(llm_request, model_name=target_model)
        est_prompt_tokens = est["prompt_tokens"]
        est_cached_tokens = est["cached_tokens"]

        is_exceeded, reason, preflight_status = CostTracker.check_preflight_budget(
            model_name=target_model,
            estimated_prompt_tokens=est_prompt_tokens,
            estimated_cached_tokens=est_cached_tokens,
            run_id=turn_id,
            session_id=session_id,
            agent_name=agent_name,
            max_prompt_tokens_override=self.max_prompt_tokens,
        )

        if not is_exceeded:
            return None

        est_call_cost = preflight_status.get("estimated_call_cost_usd", 0.0)
        scope = preflight_status.get("scope")

        # 1. Downgrade mode: switch ONLY per-request llm_request.model to fallback_model (never mutating shared agent.model)
        if (
            self.on_budget_exceeded == "downgrade"
            and scope != "max_prompt_tokens"
            and self.fallback_model
            and target_model != self.fallback_model
        ):
            downgraded_cost = CostTracker.calculate_call_cost(
                model_name=self.fallback_model,
                prompt_tokens=est_prompt_tokens,
                completion_tokens=0,
                cached_tokens=est_cached_tokens,
            )
            avoided_cost = max(0.0, round(est_call_cost - downgraded_cost, 7))
            if hasattr(llm_request, "model"):
                llm_request.model = self.fallback_model
            self._record_downgrade(scope, turn_id, session_id, agent_name)

            CostTracker.record_preflight_event(
                run_id=turn_id,
                session_id=session_id,
                action="downgraded",
                estimated_prompt_tokens=est_prompt_tokens,
                avoided_cost_usd=avoided_cost,
            )
            msg = (
                f"⚠️ [FinOps Pre-Flight Guard] Downgraded outgoing request model from {target_model} "
                f"to {self.fallback_model} before execution: {reason} "
                f"(new est. call cost: ${downgraded_cost:.6f}, saved ${avoided_cost:.6f})"
            )
            print(msg, flush=True)
            logger.warning(msg)
            return None

        # 2. Halt mode: short-circuit before the network request is sent ($0.00 cloud cost)
        if self.on_budget_exceeded == "halt" or scope == "max_prompt_tokens":
            CostTracker.record_preflight_event(
                run_id=turn_id,
                session_id=session_id,
                action="blocked",
                estimated_prompt_tokens=est_prompt_tokens,
                avoided_cost_usd=est_call_cost,
            )
            CostTracker.record_task_status(
                session_id=session_id,
                run_id=turn_id,
                status="budget_exceeded",
                error=reason,
            )
            halt_msg = (
                f"🛑 [FinOps Pre-Flight Guard] Request blocked before LLM call "
                f"($0.00 spent, avoided ~${est_call_cost:.4f} / {est_prompt_tokens:,} input tokens): {reason}"
            )
            print(halt_msg, flush=True)
            logger.warning(halt_msg)
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=f"⚠️ [FinOps Pre-Flight Guard] Request blocked before execution: {reason}"
                        )
                    ],
                )
            )

        # 3. Warn mode: log pre-flight warning and let request proceed
        warn_msg = f"⚠️ [FinOps Pre-Flight Guard] Warning: {reason}"
        print(warn_msg, flush=True)
        logger.warning(warn_msg)
        return None

    @staticmethod
    def _extract_usage_tokens(usage: Any, model_name: str = "") -> tuple[int, int, int, int, int]:
        """Extracts (prompt, completion, thoughts, cached, cache_creation) tokens across Gemini, OpenAI, and Anthropic."""
        def _g(obj: Any, *keys: str) -> int | None:
            for k in keys:
                v = obj.get(k) if isinstance(obj, dict) else getattr(obj, k, None)
                if v is not None and not isinstance(v, (dict, list, tuple)):
                    try:
                        # Guard against MagicMock returning truthy Mock objects on unknown attributes
                        if type(v).__name__ in ("MagicMock", "Mock", "AsyncMock"):
                            continue
                        return max(0, int(v))
                    except (TypeError, ValueError):
                        pass
            return None

        def _sub(obj: Any, *keys: str) -> Any:
            for k in keys:
                s = obj.get(k) if isinstance(obj, dict) else getattr(obj, k, None)
                if s is not None and type(s).__name__ not in ("MagicMock", "Mock", "AsyncMock"):
                    return s
            return None

        has_gemini_p = _g(usage, "prompt_token_count") is not None
        has_openai_p = _g(usage, "prompt_tokens") is not None
        has_anth_in = _g(usage, "input_tokens") is not None
        has_gemini_c = _g(usage, "candidates_token_count") is not None
        has_gemini_th = _g(usage, "thoughts_token_count", "thoughts_tokens") is not None

        p_details = _sub(usage, "prompt_tokens_details", "input_tokens_details")
        c_details = _sub(usage, "completion_tokens_details", "output_tokens_details")

        p_tok = _g(usage, "prompt_token_count", "prompt_tokens", "input_tokens") or 0
        c_tok = _g(usage, "candidates_token_count", "completion_tokens", "output_tokens") or 0
        th_tok = (
            _g(usage, "thoughts_token_count", "thoughts_tokens", "reasoning_tokens")
            if _g(usage, "thoughts_token_count", "thoughts_tokens", "reasoning_tokens") is not None
            else ((_g(c_details, "reasoning_tokens") if c_details is not None else None) or 0)
        )
        ca_tok = (
            _g(usage, "cached_content_token_count", "cached_tokens", "cache_read_input_tokens")
            if _g(usage, "cached_content_token_count", "cached_tokens", "cache_read_input_tokens") is not None
            else ((_g(p_details, "cached_tokens") if p_details is not None else None) or 0)
        )
        cc_tok = _g(usage, "cache_creation_input_tokens") or 0

        if (
            not has_gemini_p
            and not has_openai_p
            and has_anth_in
            and (
                _g(usage, "cache_read_input_tokens") is not None
                or _g(usage, "cache_creation_input_tokens") is not None
                or "claude" in (model_name or "").lower()
            )
        ):
            p_tok = p_tok + ca_tok + cc_tok

        if not has_gemini_c and not has_gemini_th and th_tok > 0 and c_tok >= th_tok:
            c_tok = c_tok - th_tok

        return p_tok, c_tok, th_tok, ca_tok, cc_tok

    _PER_QUERY_GROUNDING_RE = re.compile(r"gemini-(?:[3-9]|\d{2,})", re.IGNORECASE)

    @staticmethod
    def _extract_grounding_metadata(llm_response: Any) -> Any | None:
        """Extracts non-mock `grounding_metadata` from `llm_response` or its first candidate."""
        if llm_response is None:
            return None
        g_meta = getattr(llm_response, "grounding_metadata", None)
        if g_meta is None or type(g_meta).__name__ in ("MagicMock", "Mock", "AsyncMock"):
            cands = getattr(llm_response, "candidates", None)
            if isinstance(cands, (list, tuple)) and cands:
                cand_gm = getattr(cands[0], "grounding_metadata", None)
                if cand_gm is not None and type(cand_gm).__name__ not in ("MagicMock", "Mock", "AsyncMock"):
                    g_meta = cand_gm
                else:
                    g_meta = None
            else:
                g_meta = None
        if g_meta is None:
            return None
        queries = g_meta.get("web_search_queries") if isinstance(g_meta, dict) else getattr(g_meta, "web_search_queries", None)
        chunks = g_meta.get("grounding_chunks") if isinstance(g_meta, dict) else getattr(g_meta, "grounding_chunks", None)
        has_queries = isinstance(queries, (list, tuple)) and len(queries) > 0
        has_chunks = isinstance(chunks, (list, tuple)) and len(chunks) > 0
        return g_meta if (has_queries or has_chunks) else None

    @classmethod
    def _is_per_query_grounding_model(cls, model_name: str | None) -> bool:
        """Returns True for Gemini 3+/4+ models (billed per executed search query vs. 1 per grounded prompt on <=2.5)."""
        if not model_name:
            return False
        bare = model_name.strip().lower().rsplit("/", 1)[-1]
        return bool(cls._PER_QUERY_GROUNDING_RE.search(bare))

    def _record_server_side_grounding_if_present(
        self,
        *,
        callback_context: Any,
        llm_response: Any = None,
        turn_id: str,
        session_id: str,
        agent_name: str,
        model_name: str | None = None,
        fallback_grounding: Any = None,
    ) -> bool:
        """Detects server-side Gemini Grounding (`llm_response.grounding_metadata`) and records grounding fees."""
        g_meta = self._extract_grounding_metadata(llm_response) or fallback_grounding
        if g_meta is None:
            return False

        queries = (
            g_meta.get("web_search_queries")
            if isinstance(g_meta, dict)
            else getattr(g_meta, "web_search_queries", None)
        )
        chunks = (
            g_meta.get("grounding_chunks")
            if isinstance(g_meta, dict)
            else getattr(g_meta, "grounding_chunks", None)
        )
        has_queries = isinstance(queries, (list, tuple)) and len(queries) > 0
        has_chunks = isinstance(chunks, (list, tuple)) and len(chunks) > 0
        if not has_queries and not has_chunks:
            return False

        # Inspect agent tools to distinguish Enterprise Web Search, Google Maps Grounding, Vertex AI Search, or Google Search
        g_tool_type = "vertex_grounding_google_search"
        g_display_name = "google_search"
        custom_override_fee: float | None = None
        agent_obj = getattr(callback_context, "agent", None) if callback_context is not None else None
        if agent_obj is None and callback_context is not None:
            inv_ctx = getattr(callback_context, "invocation_context", None) or getattr(callback_context, "_invocation_context", None)
            agent_obj = getattr(inv_ctx, "agent", None) if inv_ctx is not None else None
        agent_tools = getattr(agent_obj, "tools", None) if agent_obj is not None else None
        has_direct_grounding_tool = False
        has_propagating_agent_tool = False
        if isinstance(agent_tools, (list, tuple)):
            for t in agent_tools:
                if self._is_delegating_agent_tool(t) and getattr(t, "propagate_grounding_metadata", False):
                    has_propagating_agent_tool = True
                t_type, t_fee, _ = self._classify_paid_tool(t)
                raw_tname = getattr(t, "name", None)
                clean_tname = raw_tname.strip().lower() if isinstance(raw_tname, str) else ""
                if t_type in (
                    "web_grounding_enterprise",
                    "google_maps_grounding",
                    "vertex_grounding_private",
                    "vertex_grounding_google_search",
                ):
                    has_direct_grounding_tool = True
                    g_tool_type = t_type
                    g_display_name = raw_tname if isinstance(raw_tname, str) and raw_tname else t_type
                    break
                if clean_tname in self.tool_rates and any(
                    gk in clean_tname for gk in ("google_search", "enterprise_web_search", "google_maps", "vertex_search", "vertex_ai_search", "grounding")
                ):
                    has_direct_grounding_tool = True
                    g_tool_type = clean_tname
                    g_display_name = raw_tname or clean_tname
                    custom_override_fee = t_fee
                    break

        gm_fingerprint = (
            tuple(str(q) for q in queries) if has_queries else (),
            len(chunks) if has_chunks else 0,
        )
        # Guard against propagated `temp:_adk_grounding_metadata` from `GoogleSearchAgentTool`
        # if a parent agent carries `propagate_grounding_metadata=True` without its own built-in grounding tool.
        if has_propagating_agent_tool and not has_direct_grounding_tool:
            already_billed = self._billed_propagated_grounding.get(turn_id)
            if already_billed and (id(g_meta) in already_billed or gm_fingerprint in already_billed):
                return False

        if not has_queries and has_chunks and g_tool_type == "vertex_grounding_google_search":
            # Check chunk types (maps vs retrieved_context vs web)
            first_chunk = chunks[0]
            has_maps = (
                first_chunk.get("maps") is not None
                if isinstance(first_chunk, dict)
                else getattr(first_chunk, "maps", None) is not None
            )
            has_retrieved = (
                first_chunk.get("retrieved_context") is not None
                if isinstance(first_chunk, dict)
                else getattr(first_chunk, "retrieved_context", None) is not None
            )
            if has_maps:
                g_tool_type = "google_maps_grounding"
                g_display_name = "google_maps_grounding"
            elif has_retrieved:
                g_tool_type = "vertex_grounding_private"
                g_display_name = "vertex_ai_search"

        # Gemini 3+ bills per executed search query; Gemini 2.5 and earlier bill 1 fee per grounded prompt
        if has_queries and self._is_per_query_grounding_model(model_name):
            call_count = len(queries)
        else:
            call_count = 1

        billed_set = self._billed_propagated_grounding.get(turn_id)
        if billed_set is None:
            billed_set = set()
            self._record_bounded_ts(self._billed_propagated_grounding, turn_id, billed_set)
        billed_set.add(id(g_meta))
        billed_set.add(gm_fingerprint)

        dedup_key = f"{turn_id}:{agent_name}:{g_tool_type}"
        prev_cnt = int(self._server_grounded_turns.get(dedup_key, 0) or 0)
        self._record_bounded_ts(self._server_grounded_turns, dedup_key, prev_cnt + 1)
        cost = CostTracker.record_tool_call(
            run_id=turn_id,
            session_id=session_id,
            tool_name=g_tool_type,
            count=call_count,
            task_name=g_display_name,
            custom_cost_usd=custom_override_fee,
            agent_name=agent_name,
            provider="google",
        )
        msg = (
            f"[FinOps Grounding] turn={turn_id[:8]} session={session_id[:8]} "
            f"agent={agent_name} tool={g_display_name} count={call_count} fee=${cost:.6f}"
        )
        print(msg, flush=True)
        logger.info(msg)
        return True

    def _flush_partial_usage(
        self,
        turn_id: str,
        session_id: str,
        fallback_agent_model: str | None = None,
        raw_turn_id: str | None = None,
    ) -> None:
        """Flushes any buffered partial streaming usage or grounding for `raw_turn_id` / `turn_id`."""
        prefixes = [f"{raw_turn_id}:"] if (raw_turn_id and raw_turn_id != turn_id) else [f"{turn_id}:"]
        for prefix in prefixes:
            for k in [k for k in list(self._last_partial_usage.keys()) if k.startswith(prefix)]:
                usage, model_version = self._last_partial_usage.pop(k)
                start_ns = self._model_start_ns.pop(k, None)
                ttft_ms = self._model_ttft_ms.pop(k, None)
                flushed_lat = (
                    round(max(0.0, (time.perf_counter_ns() - int(start_ns)) / 1_000_000.0), 2)
                    if start_ns is not None
                    else None
                )
                agent_name = k[len(prefix) :] or "root_agent"
                resolved_model = (
                    (model_version if isinstance(model_version, str) and model_version else None)
                    or self._lookup_active_downgrade(turn_id, session_id, agent_name)
                    or fallback_agent_model
                    or self.default_model
                )
                p_tok, c_tok, th_tok, ca_tok, cc_tok = self._extract_usage_tokens(usage, resolved_model)
                CostTracker.record_usage(
                    run_id=turn_id,
                    session_id=session_id,
                    model_name=resolved_model,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    latency_ms=flushed_lat,
                    ttft_ms=ttft_ms,
                    thoughts_tokens=th_tok,
                    cached_tokens=ca_tok,
                    cache_creation_tokens=cc_tok,
                    task_name=agent_name,
                    agent_name=agent_name,
                )
            for gk in [gk for gk in list(self._last_partial_grounding.keys()) if gk.startswith(prefix)]:
                g_meta, cb_ctx, g_model_ver = self._last_partial_grounding.pop(gk)
                g_agent = gk[len(prefix) :] or "root_agent"
                g_resolved_model = (
                    (g_model_ver if isinstance(g_model_ver, str) and g_model_ver else None)
                    or self._lookup_active_downgrade(turn_id, session_id, g_agent)
                    or fallback_agent_model
                    or self.default_model
                )
                self._record_server_side_grounding_if_present(
                    callback_context=cb_ctx,
                    turn_id=turn_id,
                    session_id=session_id,
                    agent_name=g_agent,
                    model_name=g_resolved_model,
                    fallback_grounding=g_meta,
                )

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        """Intercepts LLM responses to record token usage, server-side grounding, cost, and budget limits."""
        raw_turn, _ = self._extract_raw_ids(callback_context)
        turn_id, session_id = self._extract_ids(callback_context)
        agent_name = self._extract_agent_name(callback_context)
        partial_key = f"{raw_turn}:{agent_name}"

        usage = getattr(llm_response, "usage_metadata", None) or getattr(llm_response, "usage", None)
        if type(usage).__name__ in ("MagicMock", "Mock", "AsyncMock") and getattr(llm_response, "usage_metadata", None) is not None:
            usage = getattr(llm_response, "usage_metadata", None)
        raw_mv = getattr(llm_response, "model_version", None)
        if not isinstance(raw_mv, str) or not raw_mv.strip():
            alt_mv = getattr(llm_response, "model", None)
            model_version = alt_mv.strip() if isinstance(alt_mv, str) and alt_mv.strip() else None
        else:
            model_version = raw_mv.strip()

        # In SSE / live streaming mode, ADK calls after_model_callback once per streamed
        # partial chunk (llm_response.partial == True) with cumulative usage_metadata,
        # followed by one final aggregated LlmResponse (partial == False / None).
        # Skip partial chunks so a streamed model call is recorded only once.
        if getattr(llm_response, "partial", None) is True:
            if partial_key not in self._model_ttft_ms and partial_key in self._model_start_ns:
                ttft_val = round(
                    max(0.0, (time.perf_counter_ns() - int(self._model_start_ns[partial_key])) / 1_000_000.0), 2
                )
                self._record_bounded_ts(self._model_ttft_ms, partial_key, ttft_val)
            if usage is not None:
                self._record_bounded_ts(self._last_partial_usage, partial_key, (usage, model_version))
            partial_gm = self._extract_grounding_metadata(llm_response)
            if partial_gm is not None:
                self._record_bounded_ts(self._last_partial_grounding, partial_key, (partial_gm, callback_context, model_version))
            return None

        partial_fallback = self._last_partial_usage.pop(partial_key, None)
        partial_gm_entry = self._last_partial_grounding.pop(partial_key, None)
        start_ns = self._model_start_ns.pop(partial_key, None)
        ttft_ms = self._model_ttft_ms.pop(partial_key, None)
        llm_latency_ms = (
            round(max(0.0, (time.perf_counter_ns() - int(start_ns)) / 1_000_000.0), 2)
            if start_ns is not None
            else None
        )
        if usage is None and partial_fallback is not None:
            usage, fallback_model_ver = partial_fallback
            if not model_version:
                model_version = fallback_model_ver
        if not model_version and partial_gm_entry is not None and partial_gm_entry[2]:
            model_version = partial_gm_entry[2]

        model_name = (
            model_version
            or self._lookup_active_downgrade(turn_id, session_id, agent_name)
            or self._resolve_agent_configured_model(callback_context)
            or self.default_model
        )

        if usage:
            prompt_tokens, completion_tokens, thoughts_tokens, cached_tokens, cache_creation_tokens = (
                self._extract_usage_tokens(usage, model_name)
            )

            record = CostTracker.record_usage(
                run_id=turn_id,
                session_id=session_id,
                model_name=model_name,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=llm_latency_ms,
                ttft_ms=ttft_ms,
                thoughts_tokens=thoughts_tokens,
                cached_tokens=cached_tokens,
                cache_creation_tokens=cache_creation_tokens,
                task_name=agent_name,
                agent_name=agent_name,
            )
            savings_str = ""
            if record.get("savings_usd", 0.0) > 0:
                savings_str = f" | 💰 Saved ${record['savings_usd']:.6f} ({record['savings_pct']}%) via Context Caching"

            # Enrich ADK's active OpenTelemetry span (e.g. when running with --trace_to_cloud)
            try:
                from opentelemetry import trace

                current_span = trace.get_current_span()
                if current_span and current_span.is_recording():
                    current_span.set_attribute("gen_ai.finops.agent_name", agent_name)
                    current_span.set_attribute("gen_ai.finops.model", model_name)
                    current_span.set_attribute("gen_ai.finops.cost_usd", float(record.get("cost_usd", 0.0)))
                    current_span.set_attribute("gen_ai.finops.savings_usd", float(record.get("savings_usd", 0.0)))
                    current_span.set_attribute("gen_ai.finops.savings_pct", float(record.get("savings_pct", 0.0)))
                    current_span.set_attribute("gen_ai.usage.thoughts_tokens", int(thoughts_tokens))
                    current_span.set_attribute("gen_ai.usage.cached_tokens", int(cached_tokens))
                    if record.get("latency_ms", 0.0) > 0:
                        current_span.set_attribute("gen_ai.finops.llm_latency_ms", float(record["latency_ms"]))
                    if record.get("ttft_ms", 0.0) > 0:
                        current_span.set_attribute("gen_ai.finops.ttft_ms", float(record["ttft_ms"]))
                    if record.get("output_tokens_per_sec", 0.0) > 0:
                        current_span.set_attribute(
                            "gen_ai.finops.output_tokens_per_sec", float(record["output_tokens_per_sec"])
                        )
            except Exception:
                pass

            perf_parts: list[str] = []
            if record.get("latency_ms", 0.0) > 0:
                perf_parts.append(f"latency={record['latency_ms']:.1f}ms")
            if record.get("ttft_ms", 0.0) > 0:
                perf_parts.append(f"ttft={record['ttft_ms']:.1f}ms")
            if record.get("output_tokens_per_sec", 0.0) > 0:
                perf_parts.append(f"throughput={record['output_tokens_per_sec']:.1f}tok/s")
            perf_str = (" | " + " ".join(perf_parts)) if perf_parts else ""

            fallback_str = (
                " | ⚠️ [FALLBACK RATE - register via CostTracker.register_rate_card()]"
                if record.get("is_fallback_rate")
                else ""
            )
            msg = (
                f"[FinOps LLM] turn={turn_id[:8]} session={session_id[:8]} agent={agent_name} model={model_name} "
                f"tokens={record.get('total_tokens')} (prompt={prompt_tokens}, completion={completion_tokens}, thoughts={thoughts_tokens}, cached={cached_tokens}) "
                f"cost=${record.get('cost_usd', 0.0):.6f}{perf_str}{savings_str}{fallback_str}"
            )
            print(msg, flush=True)
            logger.info(msg)

        # Detect and bill server-side Gemini Grounding (`grounding_metadata` on final or streamed partial chunk)
        grounding_recorded = self._record_server_side_grounding_if_present(
            callback_context=callback_context,
            llm_response=llm_response,
            turn_id=turn_id,
            session_id=session_id,
            agent_name=agent_name,
            model_name=model_name,
            fallback_grounding=partial_gm_entry[0] if partial_gm_entry is not None else None,
        )

        if usage or grounding_recorded:
            # Post-model Budget Guard check
            is_exceeded, reason, status = CostTracker.check_budget(
                run_id=turn_id, session_id=session_id, agent_name=agent_name
            )
            if is_exceeded:
                if self.on_budget_exceeded == "halt":
                    CostTracker.record_task_status(
                        session_id=session_id,
                        run_id=turn_id,
                        status="budget_exceeded",
                        error=reason,
                    )
                    msg = f"⚠️ [FinOps Budget Guard] {reason}"
                    print(msg, flush=True)
                    logger.warning(msg)
                    raise BudgetExceededError(
                        message=reason or "Budget limit exceeded",
                        current_cost_usd=status.get("current_cost_usd", 0.0),
                        budget_limit_usd=status.get("budget_limit_usd", 0.0),
                        scope=status.get("scope", "session"),
                        session_id=session_id,
                    )
                elif self.on_budget_exceeded == "downgrade":
                    if self.fallback_model:
                        self._record_downgrade(status.get("scope"), turn_id, session_id, agent_name)
                    msg = f"⚠️ [FinOps Budget Guard] Budget limit reached; subsequent model calls downgraded to {self.fallback_model}."
                    print(msg, flush=True)
                    logger.warning(msg)
                else:  # "warn"
                    msg = f"⚠️ [FinOps Budget Guard] Warning: {reason}"
                    print(msg, flush=True)
                    logger.warning(msg)

        return None

    async def on_event_callback(
        self, *, invocation_context: InvocationContext, event: Any
    ) -> Any | None:
        """Attaches FinOps cost metrics (both turn and session) to event state_delta so ADK Web UI updates session state in real-time."""
        if getattr(event, "partial", None) is True:
            return event

        turn_id, session_id = self._extract_ids(invocation_context)

        summary = CostTracker.get_summary(run_id=turn_id, session_id=session_id, pop=False)
        if summary and hasattr(event, "actions") and event.actions is not None:
            if event.actions.state_delta is None:
                event.actions.state_delta = {}
            event.actions.state_delta["finops_cost"] = summary

        return event

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict,
    ) -> dict | None:
        """Intercepts tool executions to record explicit @billable, Search, and Grounding fees for turn and session."""
        from .billable import extract_billable_spec, is_error_tool_result
        from .rate_card import _GOOGLE_GROUNDING_TOOLS

        turn_id, session_id = self._extract_ids(tool_context)
        agent_name = self._extract_agent_name(tool_context)
        tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", "tool")
        clean_name = str(tool_name).strip().lower()
        is_delegating_agent = self._is_delegating_agent_tool(tool)
        if is_delegating_agent:
            self._pop_nested_agent_tool_scope(turn_id, agent_name, str(tool_name), tool_context)
        err_dedup_key = self._tool_timing_key(turn_id, agent_name, clean_name, tool_context)
        reg = CostTracker.get_registry()

        # Avoid double-charging if a sibling plugin recovered from `on_tool_error_callback`
        if self._charged_error_tools.pop(err_dedup_key, None):
            return None

        tool_latency_ms = self._pop_tool_elapsed_ms(turn_id, agent_name, str(tool_name), tool_context)
        tool_class_name = tool.__class__.__name__.lower()
        tool_module = getattr(tool.__class__, "__module__", "").lower()

        custom_cost_usd: float | None = None
        provider: str | None = None
        tool_type: str | None = None
        tool_call_count = 1

        # 1. Inspect explicit @billable decorator or ADK tool custom_metadata
        billable_spec = extract_billable_spec(tool)
        if billable_spec is not None:
            computed_fee = billable_spec.compute_fee(tool_args=tool_args, result=result)
            if computed_fee > 0.0:
                tool_type = (billable_spec.tool_name or clean_name).strip().lower()
                custom_cost_usd = computed_fee
                provider = billable_spec.provider
        # 2. Check plugin-level tool_rates (overrides MCP/AgentTool skip so explicit tool_rates are billed)
        elif clean_name in self.tool_rates:
            if not is_error_tool_result(result):
                tool_type = clean_name
                custom_cost_usd = self.tool_rates[clean_name]
        # 3a. Skip delegating `AgentTool` wrappers (`GoogleSearchAgentTool`, etc. with `include_plugins=True`)
        # because `FinOpsCostPlugin` already billed the wrapped sub-agent's LLM calls and `grounding_metadata` queries.
        elif is_delegating_agent:
            if (
                clean_name in reg.registered_tools
                and clean_name not in _GOOGLE_GROUNDING_TOOLS
                and not is_error_tool_result(result)
            ):
                tool_type = clean_name
        # 3b. Skip un-decorated MCP tools unless explicitly registered outside default grounding tools
        elif "mcp" in tool_module or "mcp" in tool_class_name:
            if (
                clean_name in reg.registered_tools
                and clean_name not in _GOOGLE_GROUNDING_TOOLS
                and not is_error_tool_result(result)
            ):
                tool_type = clean_name
        # 4. Enterprise Web Search Grounding ($45 / 1,000 queries)
        elif (
            "enterprise_web_search" in clean_name
            or "web_grounding_enterprise" in clean_name
            or "enterprisewebsearch" in tool_class_name
            or hasattr(tool, "enterprise_web_search")
        ):
            if not is_error_tool_result(result):
                tool_type = "web_grounding_enterprise"
                provider = "google"
        # 5. Google Maps Grounding ($25 / 1,000 queries)
        elif (
            "google_maps" in clean_name
            or "maps_grounding" in clean_name
            or "googlemaps" in tool_class_name
            or hasattr(tool, "google_maps")
        ):
            if not is_error_tool_result(result):
                tool_type = "google_maps_grounding"
                provider = "google"
        # 6. Google Search / Web Grounding ($14 / 1,000 queries)
        elif (
            "google_search" in clean_name
            or "googlesearch" in tool_class_name
            or hasattr(tool, "google_search")
        ):
            if not is_error_tool_result(result):
                tool_type = "vertex_grounding_google_search"
                provider = "google"
        # 7. Vertex AI Search / Datastore Grounding ($2.50 / 1,000 queries)
        elif (
            any(k in clean_name for k in ("vertex_search", "vertex_ai_search", "vertex_grounding"))
            or any(k in tool_class_name for k in ("vertexsearch", "vertexaisearch", "groundingtool"))
            or hasattr(tool, "vertex_ai_search")
            or hasattr(tool, "data_store_id")
        ):
            if not is_error_tool_result(result):
                tool_type = "vertex_grounding_private"
                provider = "google"
        # 8. Custom non-grounding tool registered in CostTracker
        elif clean_name in reg.registered_tools:
            if not is_error_tool_result(result):
                tool_type = clean_name

        # If an isolated `AgentTool(..., include_plugins=False, propagate_grounding_metadata=True)` ran without plugins,
        # inspect `temp:_adk_grounding_metadata` on `tool_context.state` to determine actual executed query count.
        if (
            tool_type
            and self._is_agent_tool(tool)
            and not is_delegating_agent
            and getattr(tool, "propagate_grounding_metadata", False)
        ):
            state_obj = getattr(tool_context, "state", None)
            if hasattr(state_obj, "get"):
                prop_gm = state_obj.get("temp:_adk_grounding_metadata")
                if prop_gm is None:
                    tool_type = None
                else:
                    prop_queries = (
                        prop_gm.get("web_search_queries")
                        if isinstance(prop_gm, dict)
                        else getattr(prop_gm, "web_search_queries", None)
                    )
                    sub_agent = getattr(tool, "agent", None)
                    sub_model_raw = getattr(sub_agent, "model", None) if sub_agent is not None else None
                    sub_model = (
                        sub_model_raw
                        if isinstance(sub_model_raw, str)
                        else getattr(sub_model_raw, "model", None)
                    )
                    if (
                        isinstance(prop_queries, (list, tuple))
                        and len(prop_queries) > 0
                        and self._is_per_query_grounding_model(sub_model if isinstance(sub_model, str) else None)
                    ):
                        tool_call_count = len(prop_queries)

        # Deduplicate against server-side grounding_metadata already recorded in after_model_callback
        if tool_type:
            g_dedup_key = f"{turn_id}:{agent_name}:{tool_type}"
            rem_cnt = int(self._server_grounded_turns.get(g_dedup_key, 0) or 0)
            if rem_cnt > 0:
                if rem_cnt <= 1:
                    self._server_grounded_turns.pop(g_dedup_key, None)
                else:
                    self._server_grounded_turns[g_dedup_key] = rem_cnt - 1
                tool_type = None

        if tool_type:
            cost = CostTracker.record_tool_call(
                run_id=turn_id,
                session_id=session_id,
                tool_name=tool_type,
                count=tool_call_count,
                task_name=str(tool_name),
                custom_cost_usd=custom_cost_usd,
                latency_ms=tool_latency_ms,
                update_run_latency=True,
                agent_name=agent_name,
                provider=provider,
            )
            try:
                from opentelemetry import trace

                current_span = trace.get_current_span()
                if current_span and current_span.is_recording():
                    current_span.set_attribute("gen_ai.finops.tool_name", str(tool_name))
                    current_span.set_attribute("gen_ai.finops.tool_fee_usd", float(cost))
                    if tool_latency_ms is not None and tool_latency_ms > 0:
                        current_span.set_attribute("gen_ai.finops.tool_latency_ms", float(tool_latency_ms))
            except Exception:
                pass
            is_grounding = tool_type in (
                "vertex_grounding_google_search",
                "vertex_grounding_private",
                "google_search",
                "google_maps_grounding",
                "google_maps",
                "vertex_grounding_maps",
                "web_grounding",
                "web_grounding_enterprise",
                "enterprise_web_search",
                "vertex_search",
                "vertex_ai_search",
            )
            log_prefix = "[FinOps Grounding]" if is_grounding else "[FinOps Tool]"
            lat_str = f" latency={tool_latency_ms:.1f}ms" if (tool_latency_ms is not None and tool_latency_ms > 0) else ""
            msg = f"{log_prefix} turn={turn_id[:8]} session={session_id[:8]} agent={agent_name} tool={tool_name} fee=${cost:.6f}{lat_str}"
            print(msg, flush=True)
            logger.info(msg)

            # Post-tool Budget Guard check
            if cost > 0:
                is_exceeded, reason, status = CostTracker.check_budget(
                    run_id=turn_id, session_id=session_id, agent_name=agent_name
                )
                if is_exceeded:
                    if self.on_budget_exceeded == "halt":
                        CostTracker.record_task_status(
                            session_id=session_id,
                            run_id=turn_id,
                            status="budget_exceeded",
                            error=reason,
                        )
                        warn_msg = f"⚠️ [FinOps Budget Guard] {reason}"
                        print(warn_msg, flush=True)
                        logger.warning(warn_msg)
                        raise BudgetExceededError(
                            message=reason or "Budget limit exceeded after paid tool execution",
                            current_cost_usd=status.get("current_cost_usd", 0.0),
                            budget_limit_usd=status.get("budget_limit_usd", 0.0),
                            scope=status.get("scope", "session"),
                            session_id=session_id,
                        )
                    elif self.on_budget_exceeded == "downgrade" and self.fallback_model:
                        self._record_downgrade(status.get("scope"), turn_id, session_id, agent_name)
        elif not is_delegating_agent and tool_latency_ms is not None and tool_latency_ms > 0:
            CostTracker.record_tool_latency(
                run_id=turn_id,
                session_id=session_id,
                agent_name=agent_name,
                tool_name=clean_name,
                latency_ms=tool_latency_ms,
            )

        return None

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
        """Gathers cumulative FinOps summary and persists it into ADK session state."""
        is_nested = self._is_nested_invocation(invocation_context)
        raw_turn, _ = self._extract_raw_ids(invocation_context)
        turn_id, session_id = self._extract_ids(invocation_context)
        self._flush_partial_usage(
            turn_id=turn_id,
            session_id=session_id,
            fallback_agent_model=self._resolve_agent_configured_model(invocation_context),
            raw_turn_id=raw_turn,
        )
        if is_nested:
            self._invocation_scopes.pop(raw_turn, None)
            return None
        self._clear_turn_ephemeral_state(turn_id)

        run_start_ns = self._run_start_ns.pop(turn_id, None)
        if run_start_ns is not None:
            turn_lat_ms = round(max(0.0, (time.perf_counter_ns() - int(run_start_ns)) / 1_000_000.0), 2)
            CostTracker.record_turn_latency(run_id=turn_id, session_id=session_id, latency_ms=turn_lat_ms)

        # Auto-detect task status from session state if set by workflow nodes/critics,
        # without overwriting an explicit status (e.g. 'budget_exceeded' or 'error') already recorded on this turn!
        existing_turn_status = CostTracker._active_runs.get(turn_id, {}).get("status", "pending")
        if hasattr(invocation_context, "session") and invocation_context.session:
            sess_state = getattr(invocation_context.session, "state", {}) or {}
            if sess_state.get("failed") or sess_state.get("is_failure"):
                CostTracker.record_task_status(
                    session_id=session_id,
                    run_id=turn_id,
                    status=sess_state.get("status", "failed"),
                    error=sess_state.get("error_reason") or sess_state.get("error"),
                )
            elif sess_state.get("status"):
                CostTracker.record_task_status(
                    session_id=session_id,
                    run_id=turn_id,
                    status=sess_state.get("status"),
                    error=sess_state.get("error_reason") or sess_state.get("error"),
                )
            elif existing_turn_status in ("pending", None, ""):
                CostTracker.record_task_status(
                    session_id=session_id,
                    run_id=turn_id,
                    status="success",
                )
        elif existing_turn_status in ("pending", None, ""):
            CostTracker.record_task_status(
                session_id=session_id,
                run_id=turn_id,
                status="success",
            )

        summary = CostTracker.get_summary(run_id=turn_id, session_id=session_id, pop=False)
        if summary:
            if hasattr(invocation_context, "session") and invocation_context.session:
                if hasattr(invocation_context.session, "state"):
                    invocation_context.session.state["finops_cost"] = summary

                if (
                    hasattr(invocation_context, "session_service")
                    and invocation_context.session_service
                ):
                    try:
                        from google.adk.events import Event, EventActions

                        event = Event(
                            author="system",
                            actions=EventActions(state_delta={"finops_cost": summary}),
                        )
                        await invocation_context.session_service.append_event(
                            session=invocation_context.session, event=event
                        )
                    except Exception as e:
                        logger.debug(
                            f"[FinOps] Could not append state event to session_service: {e}"
                        )

            turn_info = summary.get("turn", {})
            sess_info = summary.get("session", {})
            savings_info = ""
            if sess_info.get("savings_usd", 0.0) > 0:
                savings_info = f" | 💰 Total Saved: ${sess_info['savings_usd']:.6f} ({sess_info.get('savings_pct', 0.0)}%) via Caching"

            perf_info = ""
            if turn_info.get("latency_ms", 0.0) > 0 or sess_info.get("output_tokens_per_sec", 0.0) > 0:
                p_bits: list[str] = []
                if turn_info.get("latency_ms", 0.0) > 0:
                    p_bits.append(f"turn_latency={turn_info['latency_ms']:.1f}ms")
                if sess_info.get("output_tokens_per_sec", 0.0) > 0:
                    p_bits.append(f"throughput={sess_info['output_tokens_per_sec']:.1f}tok/s")
                perf_info = " | ⚡ " + " ".join(p_bits)

            msg = (
                f"[FinOps Summary] Turn tokens={turn_info.get('total_tokens', 0)} cost=${turn_info.get('total_cost_usd', 0.0):.6f} | "
                f"Session tokens={sess_info.get('total_tokens', 0)} cost=${sess_info.get('total_cost_usd', 0.0):.6f}{perf_info}{savings_info}"
            )
            print(msg, flush=True)
            logger.info(msg)

            agent_breakdown = sess_info.get("breakdown_by_agent", {})
            if agent_breakdown:
                agent_parts = [
                    f"{name}: ${data.get('total_cost_usd', 0.0):.4f} ({data.get('total_tokens', 0)} tok)"
                    for name, data in agent_breakdown.items()
                ]
                agents_msg = f"[FinOps Agents] " + " | ".join(agent_parts)
                print(agents_msg, flush=True)
                logger.info(agents_msg)

            tool_breakdown = sess_info.get("breakdown_by_tool", {})
            if tool_breakdown:
                tool_parts = [
                    f"{a_name} -> {t_name}: {t_data.get('calls', 0)} call(s) (${t_data.get('total_cost_usd', 0.0):.4f})"
                    for a_name, t_map in tool_breakdown.items()
                    if isinstance(t_map, dict)
                    for t_name, t_data in t_map.items()
                    if isinstance(t_data, dict)
                ]
                if tool_parts:
                    tools_msg = "[FinOps Tools] " + " | ".join(tool_parts)
                    print(tools_msg, flush=True)
                    logger.info(tools_msg)

            if self.render_terminal_box:
                from .display import print_summary

                print_summary(
                    summary,
                    show_optimization_insights=self.enable_optimization_advisor,
                )

            if self.exporters:
                tags = dict(self.export_tags or {})
                task_status = sess_info.get("status") or summary.get("status")
                is_fail = sess_info.get("is_failure") if sess_info.get("is_failure") is not None else summary.get("is_failure")
                if task_status:
                    tags["status"] = task_status
                if is_fail is not None:
                    tags["is_failure"] = is_fail
                if sess_info.get("error"):
                    tags["error"] = sess_info.get("error")

                for exporter in self.exporters:
                    exporter.export_summary(
                        summary=summary,
                        scope=self.export_scope,
                        tags=tags if tags else None,
                        blocking=False,
                    )
                norm_st = str(task_status or "success").lower()
                self._record_bounded_ts(self._exported_sessions, (session_id, turn_id, norm_st), True)
                self._record_bounded_ts(self._exported_sessions, (session_id, None, norm_st), True)

    async def on_model_error_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
        error: Exception,
    ) -> LlmResponse | None:
        """Captures unhandled LLM model execution errors, flushes streamed tokens, and marks the turn/session as error."""
        raw_turn, _ = self._extract_raw_ids(callback_context)
        turn_id, session_id = self._extract_ids(callback_context)
        req_model = getattr(llm_request, "model", None) if llm_request is not None else None
        fallback_m = (
            (req_model if isinstance(req_model, str) and req_model else None)
            or self._resolve_agent_configured_model(callback_context)
        )
        self._flush_partial_usage(
            turn_id=turn_id,
            session_id=session_id,
            fallback_agent_model=fallback_m,
            raw_turn_id=raw_turn,
        )
        err_status = "budget_exceeded" if isinstance(error, BudgetExceededError) else "error"
        err_msg = str(error) if isinstance(error, BudgetExceededError) else f"{type(error).__name__}: {error}"
        CostTracker.record_task_status(
            session_id=session_id,
            run_id=turn_id,
            status=err_status,
            error=err_msg,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Captures unhandled tool execution errors.

        Respects `@billable(charge_on_error=True)` if configured; otherwise skips charging
        and records the error reason if the run later aborts.
        """
        from .billable import extract_billable_spec

        turn_id, session_id = self._extract_ids(tool_context)
        agent_name = self._extract_agent_name(tool_context)
        tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", "tool")
        clean_name = str(tool_name).strip().lower()
        is_delegating_agent = self._is_delegating_agent_tool(tool)
        if is_delegating_agent:
            self._pop_nested_agent_tool_scope(turn_id, agent_name, str(tool_name), tool_context)
        tool_latency_ms = self._pop_tool_elapsed_ms(turn_id, agent_name, str(tool_name), tool_context)
        billable_spec = extract_billable_spec(tool)
        charged = False
        if billable_spec is not None and billable_spec.charge_on_error:
            computed_fee = billable_spec.compute_fee(tool_args=tool_args, result=error)
            if computed_fee > 0.0:
                tool_type = (billable_spec.tool_name or clean_name).strip().lower()
                err_dedup_key = self._tool_timing_key(turn_id, agent_name, clean_name, tool_context)
                self._record_bounded_ts(self._charged_error_tools, err_dedup_key, True)
                CostTracker.record_tool_call(
                    run_id=turn_id,
                    session_id=session_id,
                    tool_name=tool_type,
                    count=1,
                    task_name=str(tool_name),
                    custom_cost_usd=computed_fee,
                    latency_ms=tool_latency_ms,
                    update_run_latency=True,
                    agent_name=agent_name,
                    provider=billable_spec.provider,
                )
                charged = True
        if not charged and not is_delegating_agent and tool_latency_ms is not None and tool_latency_ms > 0:
            CostTracker.record_tool_latency(
                run_id=turn_id,
                session_id=session_id,
                agent_name=agent_name,
                tool_name=clean_name,
                latency_ms=tool_latency_ms,
            )
        return None

    async def on_agent_error_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
        error: Exception,
    ) -> None:
        """Captures unhandled exceptions escaping an ADK agent."""
        turn_id, session_id = self._extract_ids(callback_context)
        err_status = "budget_exceeded" if isinstance(error, BudgetExceededError) else "error"
        err_msg = str(error) if isinstance(error, BudgetExceededError) else f"{type(error).__name__}: {error}"
        CostTracker.record_task_status(
            session_id=session_id,
            run_id=turn_id,
            status=err_status,
            error=err_msg,
        )

    async def on_run_error_callback(
        self,
        *,
        invocation_context: InvocationContext,
        error: Exception,
    ) -> None:
        """Automatically records wasted spend and flushes telemetry when an unhandled exception escapes the ADK Runner."""
        is_nested = self._is_nested_invocation(invocation_context)
        raw_turn, _ = self._extract_raw_ids(invocation_context)
        turn_id, session_id = self._extract_ids(invocation_context)
        self._flush_partial_usage(
            turn_id=turn_id,
            session_id=session_id,
            fallback_agent_model=self._resolve_agent_configured_model(invocation_context),
            raw_turn_id=raw_turn,
        )
        if is_nested:
            self._invocation_scopes.pop(raw_turn, None)
            return None
        self._clear_turn_ephemeral_state(turn_id)
        run_start_ns = self._run_start_ns.pop(turn_id, None)
        if run_start_ns is not None:
            turn_lat_ms = round(max(0.0, (time.perf_counter_ns() - int(run_start_ns)) / 1_000_000.0), 2)
            CostTracker.record_turn_latency(run_id=turn_id, session_id=session_id, latency_ms=turn_lat_ms)
        err_status = "budget_exceeded" if isinstance(error, BudgetExceededError) else "error"
        err_msg = str(error) if isinstance(error, BudgetExceededError) else f"{type(error).__name__}: {error}"
        self.record_task_status(
            session_id=session_id,
            run_id=turn_id,
            status=err_status,
            error=err_msg,
            auto_export=True,
        )

    def export_session(
        self,
        session_id: str,
        run_id: str | None = None,
        status: str | None = None,
        error: str | None = None,
        tags: dict[str, Any] | None = None,
        blocking: bool = False,
    ) -> None:
        """Exports a session's FinOps summary to all configured exporters (BigQuery, JSONL, CSV, OTEL).

        Useful when an unhandled exception or workflow error prevented
        after_run_callback from executing automatically.
        """
        if status:
            CostTracker.record_task_status(session_id=session_id, run_id=run_id, status=status, error=error)

        summary = CostTracker.get_summary(run_id=run_id, session_id=session_id, pop=False)
        if not summary or not self.exporters:
            return

        export_tags = dict(self.export_tags or {})
        if tags:
            export_tags.update(tags)

        sess_info = summary.get("session", {})
        task_status = status or sess_info.get("status") or summary.get("status")
        is_fail = sess_info.get("is_failure") if sess_info.get("is_failure") is not None else summary.get("is_failure")
        if task_status:
            export_tags["status"] = task_status
        if is_fail is not None:
            export_tags["is_failure"] = is_fail
        if error or sess_info.get("error"):
            export_tags["error"] = error or sess_info.get("error")

        for exporter in self.exporters:
            exporter.export_summary(
                summary=summary,
                scope=self.export_scope,
                tags=export_tags if export_tags else None,
                blocking=blocking,
            )
        norm_st = str(task_status or "success").lower()
        self._record_bounded_ts(self._exported_sessions, (session_id, run_id, norm_st), True)
        if run_id is None:
            self._record_bounded_ts(self._exported_sessions, (session_id, "", norm_st), True)

    def record_task_status(
        self,
        session_id: str,
        run_id: str | None = None,
        status: str = "success",
        error: str | None = None,
        auto_export: bool = True,
        export_to_bigquery: bool | None = None,
    ) -> dict[str, Any]:
        """Records task outcome (success vs failure) and updates efficiency metrics.

        If `auto_export` is True and the session/turn with this status was not already exported,
        it automatically exports the record to all configured exporters (BigQuery, JSONL, CSV, OpenTelemetry).

        Args:
            session_id: The session ID for the task.
            run_id: Optional turn or invocation ID.
            status: 'success', 'failed', 'error', 'aborted', or 'budget_exceeded'.
            error: Optional error message or failure reason.
            auto_export: Whether to automatically export to all configured exporters if not yet exported.
            export_to_bigquery: Deprecated alias for `auto_export` kept for backward compatibility.
        """
        res = CostTracker.record_task_status(
            session_id=session_id,
            run_id=run_id,
            status=status,
            error=error,
        )

        norm_status = str(status or "success").lower()
        should_export = export_to_bigquery if export_to_bigquery is not None else auto_export
        already_exported = (
            (session_id, run_id, norm_status) in self._exported_sessions
            or (run_id is None and (session_id, None, norm_status) in self._exported_sessions)
        )
        if should_export and self.exporters and not already_exported:
            self.export_session(
                session_id=session_id,
                run_id=run_id,
                status=status,
                error=error,
                blocking=False,
            )

        return res

    def close(self) -> None:
        """Flushes and shuts down exporter background workers."""
        for exporter in self.exporters:
            if hasattr(exporter, "close"):
                exporter.close()

