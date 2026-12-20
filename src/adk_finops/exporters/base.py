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

"""Base exporter interface for adk-finops telemetry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import json
from typing import Any


class BaseExporter(ABC):
    """Abstract base class for telemetry exporters (e.g. BigQuery, JSONL, CSV, OpenTelemetry)."""

    @abstractmethod
    def export_summary(
        self,
        summary: dict[str, Any],
        scope: str = "session",
        tags: dict[str, Any] | None = None,
        blocking: bool = False,
    ) -> None:
        """Exports a FinOps summary dictionary to the external sink."""
        pass

    def close(self) -> None:
        """Flushes and releases any exporter resources or background thread pools."""
        pass

    def _serialize_row(
        self,
        scope_data: dict[str, Any],
        scope_name: str,
        session_id: str,
        turn_id: str | None,
        budget_info: dict[str, Any] | None,
        agent_name: str | None = None,
        model_name: str | None = None,
        root_agent_name: str | None = None,
        parent_agent_name: str | None = None,
        tags: dict[str, Any] | None = None,
        include_status_fields: bool = False,
    ) -> dict[str, Any]:
        """Maps a FinOps summary dictionary to a flat telemetry row."""
        now_utc = datetime.now(timezone.utc).isoformat()
        b_limit = None
        b_util = None
        b_exceeded = False
        if budget_info:
            b_limit = budget_info.get("budget_limit_usd")
            b_util = budget_info.get("utilization_pct")
            b_exceeded = bool(budget_info.get("exceeded", False))

        breakdown_by_agent = scope_data.get("breakdown_by_agent")
        breakdown_by_model = scope_data.get("breakdown_by_model")
        breakdown_by_tool = scope_data.get("breakdown_by_tool")
        if not breakdown_by_tool and isinstance(scope_data.get("tools"), dict) and scope_data.get("tools"):
            breakdown_by_tool = {agent_name or "root_agent": scope_data["tools"]}

        eff_root = root_agent_name or scope_data.get("root_agent_name")
        if not eff_root and isinstance(breakdown_by_agent, dict) and breakdown_by_agent:
            eff_root = next(iter(breakdown_by_agent.keys()), None)

        eff_parent = parent_agent_name
        if eff_parent is None:
            eff_parent = scope_data.get("parent_agent_name")
        if eff_parent is None and agent_name and eff_root and agent_name != eff_root:
            eff_parent = eff_root

        merged_tags = dict(tags) if tags else {}
        raw_status = scope_data.get("status")
        has_explicit_status = raw_status not in (None, "", "pending") or "status" in merged_tags

        if include_status_fields:
            if eff_root:
                merged_tags.setdefault("root_agent_name", eff_root)
            if eff_parent:
                merged_tags.setdefault("parent_agent_name", eff_parent)
        elif has_explicit_status:
            # For BigQuery (`include_status_fields=False`), preserve standalone status/error/hierarchy inside `tags`
            # whenever task status was explicitly recorded (without polluting raw custom tags on pending runs).
            st_val = (raw_status if raw_status not in (None, "", "pending") else merged_tags.get("status")) or "success"
            merged_tags.setdefault("status", st_val)
            fail_val = scope_data.get("is_failure")
            if fail_val is None:
                fail_val = bool(merged_tags.get("is_failure", False))
            merged_tags.setdefault("is_failure", bool(fail_val))
            err_val = scope_data.get("error") or merged_tags.get("error")
            if err_val:
                merged_tags.setdefault("error", err_val)
            if eff_root:
                merged_tags.setdefault("root_agent_name", eff_root)
            if eff_parent:
                merged_tags.setdefault("parent_agent_name", eff_parent)

        p_tok = int(scope_data.get("prompt_tokens", 0))
        c_tok = int(scope_data.get("completion_tokens", 0))
        th_tok = int(scope_data.get("thoughts_tokens", 0))
        ca_tok = int(scope_data.get("cached_tokens", 0))
        tot_tok = int(scope_data.get("total_tokens", p_tok + c_tok + th_tok))
        tot_cost = float(scope_data.get("total_cost_usd", 0.0))
        tool_cost = float(scope_data.get("tool_cost_usd", 0.0))
        raw_llm_cost = scope_data.get("llm_cost_usd")
        llm_cost = float(raw_llm_cost) if raw_llm_cost is not None else max(0.0, round(tot_cost - tool_cost, 7))

        row: dict[str, Any] = {
            "timestamp": now_utc,
            "session_id": session_id,
            "turn_id": turn_id,
            "scope": scope_name,
            "agent_name": agent_name,
            "model_name": model_name,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "thoughts_tokens": th_tok,
            "cached_tokens": ca_tok,
            "total_tokens": tot_tok,
            "llm_cost_usd": llm_cost,
            "tool_cost_usd": tool_cost,
            "total_cost_usd": tot_cost,
            "gross_cost_usd": float(scope_data.get("gross_cost_usd", 0.0)),
            "savings_usd": float(scope_data.get("savings_usd", 0.0)),
            "savings_pct": float(scope_data.get("savings_pct", 0.0)),
            "tool_calls_count": int(
                scope_data.get("total_tool_calls", scope_data.get("tool_calls", 0))
            ),
            "latency_ms": float(scope_data.get("latency_ms", 0.0) or 0.0),
            "llm_latency_ms": float(scope_data.get("llm_latency_ms", 0.0) or 0.0),
            "tool_latency_ms": float(scope_data.get("tool_latency_ms", 0.0) or 0.0),
            "ttft_ms": float(scope_data.get("avg_ttft_ms", scope_data.get("ttft_ms", 0.0)) or 0.0),
            "output_tokens_per_sec": float(scope_data.get("output_tokens_per_sec", 0.0) or 0.0),
            "total_tokens_per_sec": float(scope_data.get("total_tokens_per_sec", 0.0) or 0.0),
            "budget_limit_usd": float(b_limit) if b_limit is not None else None,
            "budget_utilization_pct": float(b_util) if b_util is not None else None,
            "budget_exceeded": b_exceeded,
            "breakdown_by_agent": json.dumps(breakdown_by_agent) if breakdown_by_agent else None,
            "breakdown_by_model": json.dumps(breakdown_by_model) if breakdown_by_model else None,
            "breakdown_by_tool": json.dumps(breakdown_by_tool) if breakdown_by_tool else None,
            "tags": json.dumps(merged_tags) if merged_tags else None,
        }

        if include_status_fields:
            eff_st = raw_status if raw_status not in (None, "", "pending") else None
            status = eff_st or merged_tags.get("status") or "success"
            is_failure = scope_data.get("is_failure")
            if is_failure is None or raw_status == "pending":
                is_failure = bool(merged_tags.get("is_failure", False))
            error = scope_data.get("error") or merged_tags.get("error")
            row["status"] = status
            row["is_failure"] = bool(is_failure)
            row["error"] = error
            row["root_agent_name"] = eff_root
            row["parent_agent_name"] = eff_parent

        return row

    def _prepare_rows(
        self,
        summary: dict[str, Any],
        scope: str = "session",
        tags: dict[str, Any] | None = None,
        include_status_fields: bool = False,
    ) -> list[dict[str, Any]]:
        """Prepares the list of rows to export based on scope ('turn', 'session', or 'both')."""
        rows: list[dict[str, Any]] = []
        sess_info = summary.get("session", summary)
        turn_info = summary.get("turn", {})
        budget_info = summary.get("budget", sess_info.get("budget", {}))

        session_id = sess_info.get("run_id") or summary.get("session_id") or "default_session"
        turn_id = turn_info.get("run_id") or summary.get("turn_id")

        scopes_to_export = []
        if scope in ("turn", "both") and turn_info:
            scopes_to_export.append(("turn", turn_info))
        if scope in ("session", "both") and sess_info:
            scopes_to_export.append(("session", sess_info))

        for scope_name, scope_data in scopes_to_export:
            models_used = list(scope_data.get("breakdown_by_model", {}).keys())
            scope_model = models_used[0] if len(models_used) == 1 else None
            agent_breakdown = scope_data.get("breakdown_by_agent", {})
            scope_root = (
                scope_data.get("root_agent_name")
                or sess_info.get("root_agent_name")
                or (next(iter(agent_breakdown.keys()), None) if agent_breakdown else None)
            )

            scope_status = scope_data.get("status")
            scope_is_fail = scope_data.get("is_failure")
            scope_error = scope_data.get("error")

            rows.append(
                self._serialize_row(
                    scope_data=scope_data,
                    scope_name=scope_name,
                    session_id=session_id,
                    turn_id=turn_id,
                    budget_info=budget_info,
                    agent_name=None,
                    model_name=scope_model,
                    root_agent_name=scope_root,
                    parent_agent_name=None,
                    tags=tags,
                    include_status_fields=include_status_fields,
                )
            )

            for a_name, a_data in agent_breakdown.items():
                a_root = a_data.get("root_agent_name") or scope_root or a_name
                a_parent = a_data.get("parent_agent_name")
                if a_parent is None and a_name != a_root:
                    a_parent = a_root
                a_merged = dict(a_data)
                if a_merged.get("status") in (None, "", "pending") and scope_status not in (None, "", "pending"):
                    a_merged["status"] = scope_status
                    a_merged["is_failure"] = bool(scope_is_fail)
                    if scope_error and not a_merged.get("error"):
                        a_merged["error"] = scope_error
                agent_budget = (
                    budget_info
                    if (
                        isinstance(budget_info, dict)
                        and budget_info.get("scope") == "agent"
                        and budget_info.get("agent_name") == a_name
                    )
                    else None
                )
                rows.append(
                    self._serialize_row(
                        scope_data=a_merged,
                        scope_name=scope_name,
                        session_id=session_id,
                        turn_id=turn_id,
                        budget_info=agent_budget,
                        agent_name=a_name,
                        model_name=a_data.get("model_name"),
                        root_agent_name=a_root,
                        parent_agent_name=a_parent,
                        tags=tags,
                        include_status_fields=include_status_fields,
                    )
                )

            if not agent_breakdown and len(models_used) > 1:
                fallback_agent = scope_root or "default_agent"
                standalone_tool_cost = float(scope_data.get("tool_cost_usd", 0.0) or 0.0)
                standalone_tool_calls = int(scope_data.get("total_tool_calls", scope_data.get("tool_calls", 0)) or 0)
                standalone_tool_lat = float(scope_data.get("tool_latency_ms", 0.0) or 0.0)
                raw_scope_tools = scope_data.get("breakdown_by_tool")
                rekeyed_tools: dict[str, Any] | None = None
                if isinstance(raw_scope_tools, dict) and raw_scope_tools:
                    merged_tmap: dict[str, dict[str, Any]] = {}
                    for _, t_map in raw_scope_tools.items():
                        if isinstance(t_map, dict):
                            for t_k, t_v in t_map.items():
                                if isinstance(t_v, dict):
                                    cur_t = merged_tmap.setdefault(t_k, {"calls": 0, "total_cost_usd": 0.0})
                                    cur_t["calls"] += int(t_v.get("calls", 0) or 0)
                                    cur_t["total_cost_usd"] = round(
                                        cur_t["total_cost_usd"] + float(t_v.get("total_cost_usd", 0.0) or 0.0), 7
                                    )
                    if merged_tmap:
                        rekeyed_tools = {fallback_agent: merged_tmap}

                for idx, (m_name, m_data) in enumerate(scope_data.get("breakdown_by_model", {}).items()):
                    m_merged = dict(m_data)
                    m_llm_cost = float(m_merged.get("llm_cost_usd", m_merged.get("total_cost_usd", 0.0)) or 0.0)
                    m_merged["llm_cost_usd"] = m_llm_cost
                    if idx == 0 and (standalone_tool_cost > 0 or standalone_tool_calls > 0):
                        m_merged["tool_cost_usd"] = standalone_tool_cost
                        m_merged["total_tool_calls"] = standalone_tool_calls
                        m_merged["tool_latency_ms"] = standalone_tool_lat
                        m_merged["total_cost_usd"] = round(m_llm_cost + standalone_tool_cost, 7)
                        m_merged["gross_cost_usd"] = round(
                            float(m_merged.get("gross_cost_usd", m_llm_cost) or 0.0) + standalone_tool_cost, 7
                        )
                        if m_merged["gross_cost_usd"] > 0:
                            m_merged["savings_pct"] = round(
                                (float(m_merged.get("savings_usd", 0.0) or 0.0) / m_merged["gross_cost_usd"]) * 100, 1
                            )
                        if rekeyed_tools:
                            m_merged["breakdown_by_tool"] = rekeyed_tools
                    else:
                        m_merged["tool_cost_usd"] = 0.0
                        m_merged["total_tool_calls"] = 0
                        m_merged["breakdown_by_tool"] = None

                    if scope_status not in (None, "", "pending"):
                        m_merged.setdefault("status", scope_status)
                        m_merged.setdefault("is_failure", bool(scope_is_fail))
                        if scope_error:
                            m_merged.setdefault("error", scope_error)
                    rows.append(
                        self._serialize_row(
                            scope_data=m_merged,
                            scope_name=scope_name,
                            session_id=session_id,
                            turn_id=turn_id,
                            budget_info=None,
                            agent_name=fallback_agent,
                            model_name=m_name,
                            root_agent_name=fallback_agent,
                            parent_agent_name=None,
                            tags=tags,
                            include_status_fields=include_status_fields,
                        )
                    )

        return rows

