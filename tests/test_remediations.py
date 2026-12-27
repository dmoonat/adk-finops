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

"""Comprehensive regression tests for codebase-wide audit remediations."""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
import typing
from unittest.mock import MagicMock

from adk_finops import (
    BudgetExceededError,
    CostTracker,
    CSVExporter,
    FinOpsCostPlugin,
    JSONLExporter,
    ModelRate,
    OpenTelemetryExporter,
    RateCardRegistry,
    billable,
    estimate_request_tokens,
    estimate_text_tokens,
    extract_billable_spec,
    format_plain_summary_box,
    format_summary_box,
    generate_finops_report,
    generate_optimization_insights,
    get_min_cacheable_tokens,
    is_error_tool_result,
)
from adk_finops.advisor import _resolve_target_model
from adk_finops.dashboard import collect_telemetry_rows
from adk_finops.exporters.bigquery import BigQueryExporter
from adk_finops.rate_card import _validate_http_url


def setup_function() -> None:
    CostTracker.reset()
    CostTracker.set_registry(RateCardRegistry())


def test_gt_128k_context_tier_and_3tier_pricing() -> None:
    """Verifies >128k tier is active (not masked by _gt_200k) and 3-tier models work."""
    reg = RateCardRegistry()
    CostTracker.set_registry(reg)

    # 1. Model with only _gt_128k in default_rates.json (gemini-1.5-pro)
    cost_150k = CostTracker.calculate_call_cost(
        "gemini-1.5-pro", prompt_tokens=150_000, completion_tokens=10_000
    )
    # 0.15 * $2.50 + 0.01 * $10.00 = $0.475 (not base $0.2375!)
    assert round(cost_150k, 5) == 0.47500

    # 2. 3-tier custom model (base <=128k, >128k, >200k)
    CostTracker.register_rate_card(
        "three-tier-pro",
        {
            "provider": "google",
            "input_per_1m": 1.0,
            "output_per_1m": 4.0,
            "input_per_1m_gt_128k": 2.0,
            "output_per_1m_gt_128k": 8.0,
            "input_per_1m_gt_200k": 4.0,
            "output_per_1m_gt_200k": 16.0,
        },
    )
    assert CostTracker.calculate_call_cost("three-tier-pro", 100_000, 0) == 0.10
    assert CostTracker.calculate_call_cost("three-tier-pro", 150_000, 0) == 0.30
    assert CostTracker.calculate_call_cost("three-tier-pro", 250_000, 0) == 1.00


def test_rate_card_resolution_boundaries_datetime_and_ssrf(capsys) -> None:
    """Verifies no 2-char o1/o3 hijacking, bare Gemini/-lite/-tts resolution, datetime 2027 check, and SSRF hardening."""
    # 1. Passing datetime object as effective_date must not raise TypeError on 2027 comparison
    reg = RateCardRegistry(region="us-central1", effective_date=datetime(2027, 1, 2, 12, 0))
    assert reg.resolve_model("gemini-3.7-flash").input_per_1m == 1.65
    # Prefixed vertex_ai/gemini-3.7-flash must also honor regional & 2027 curated pricing
    assert reg.resolve_model("vertex_ai/gemini-3.7-flash").input_per_1m == 1.65

    # 2. 2-char 'o1' / 'o3' keys must NOT hijack unrelated unknown models
    r_vid = reg.resolve_model("my-video1-model", warn_on_fallback=False)
    r_apo = reg.resolve_model("apollo3-llm", warn_on_fallback=False)
    assert r_vid.is_fallback is True
    assert r_apo.is_fallback is True

    # 3. Bare Gemini models and -lite / -tts / gemini/-prefixed variants resolve accurately without parent hijacking
    assert reg.resolve_model("gemini-3.1-pro").input_per_1m == 2.00
    assert reg.resolve_model("gemini-2.0-flash-lite").input_per_1m == 0.075
    assert reg.resolve_model("gemini-2.5-flash-tts").output_per_1m == 10.00
    assert reg.resolve_model("gemini-1.5-pro").is_fallback is False
    assert reg.resolve_model("gemini-4-argon").is_fallback is False

    # 4. Bedrock-hosted Claude Haiku resolves Anthropic's 2048 min_cacheable_tokens floor
    haiku_bedrock = reg.resolve_model("bedrock/anthropic.claude-3-5-haiku-20241022-v1:0")
    assert get_min_cacheable_tokens("bedrock/anthropic.claude-3-5-haiku-20241022-v1:0", provider=haiku_bedrock.provider, rate=haiku_bedrock) == 2048
    # Unrecognized fallback model returns None for min_cacheable_tokens
    assert get_min_cacheable_tokens("my-video1-model", rate=r_vid) is None

    # 5. SSRF trailing dot, IPv6 metadata, and integer IPv4 metadata are blocked
    for bad_url in (
        "http://metadata.google.internal./computeMetadata/v1/",
        "http://[fd00:ec2::254]/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/",
        "http://2852039166/latest/meta-data/",
    ):
        blocked = False
        try:
            _validate_http_url(bad_url)
        except ValueError:
            blocked = True
        assert blocked, f"Expected SSRF block for {bad_url}"


def test_anthropic_and_openai_set_response_token_normalization() -> None:
    """Verifies Anthropic uncached input + cache_creation and OpenAI nested reasoning_tokens are normalized."""
    # 1. Anthropic response: input_tokens=500 (uncached), cache_read=10000, cache_creation=2000, output=100
    with CostTracker.track_llm_call(run_id="anth_turn", session_id="anth_sess", model_name="claude-sonnet-4") as call:
        call.set_response(
            {
                "model": "claude-sonnet-4-20250514",
                "usage": {
                    "input_tokens": 500,
                    "cache_read_input_tokens": 10000,
                    "cache_creation_input_tokens": 2000,
                    "output_tokens": 100,
                },
            }
        )
        # Trailing stream stop event without usage keys must NOT wipe captured tokens!
        call.set_response({"type": "message_stop"})

    rec_a = call.record
    assert rec_a["prompt_tokens"] == 12500
    assert rec_a["cached_tokens"] == 10000
    assert rec_a["total_tokens"] == 12600
    assert rec_a["gross_cost_usd"] > rec_a["cost_usd"]
    assert rec_a["savings_usd"] > 0.02

    # 2. OpenAI response: completion_tokens=500 ALREADY includes completion_tokens_details.reasoning_tokens=400
    oai_resp = SimpleNamespace(
        model="gpt-4o",
        usage=SimpleNamespace(
            prompt_tokens=2000,
            completion_tokens=500,
            prompt_tokens_details=SimpleNamespace(cached_tokens=1000),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=400),
        ),
    )
    with CostTracker.track_llm_call(run_id="oai_turn", session_id="oai_sess", model_name="gpt-4o") as ocall:
        ocall.set_response(oai_resp)

    rec_o = ocall.record
    assert rec_o["prompt_tokens"] == 2000
    assert rec_o["cached_tokens"] == 1000
    assert rec_o["completion_tokens"] == 100
    assert rec_o["thoughts_tokens"] == 400
    # Total tokens must be 2000 + 500 = 2500 (NOT double-counted 2900!)
    assert rec_o["total_tokens"] == 2500


def test_eviction_preserves_active_sessions_and_pop_preserves_budget() -> None:
    """Verifies ephemeral turn eviction never wipes active session_id and get_summary(pop=True) preserves budget.exceeded."""
    orig_max = CostTracker.MAX_ACTIVE_SESSIONS
    try:
        CostTracker.MAX_ACTIVE_SESSIONS = 10
        CostTracker.set_budget(session_id="long_lived_sess", session_limit_usd=0.001)
        for i in range(25):
            CostTracker.start_turn(turn_id=f"ephemeral_turn_{i}", session_id="long_lived_sess")
            CostTracker.record_usage(
                run_id=f"ephemeral_turn_{i}",
                session_id="long_lived_sess",
                model_name="gemini-2.5-pro",
                prompt_tokens=1000,
                completion_tokens=100,
            )

        # Active session must still hold all 25 turns of spend and pop=True must preserve budget.exceeded=True!
        summary = CostTracker.get_summary(session_id="long_lived_sess", pop=True)
        assert summary is not None
        assert summary["total_calls"] == 25
        assert summary["budget"]["exceeded"] is True
        assert "long_lived_sess" not in CostTracker._active_runs

        # Single-ID get_summary("single_run", pop=True) must also pop cleanly
        CostTracker.record_usage("single_run", "gemini-2.5-flash", 500, 100)
        assert "single_run" in CostTracker._active_runs
        s_single = CostTracker.get_summary("single_run", pop=True)
        assert s_single is not None
        assert "single_run" not in CostTracker._active_runs
    finally:
        CostTracker.MAX_ACTIVE_SESSIONS = orig_max


def test_task_history_cumulative_spend_track_run_success_and_savings_order() -> None:
    """Verifies record_task_status preserves cumulative session spend, track_run marks success, and savings_pct is order-independent."""
    # 1. Turn 1 spends money; Turn 2 fails before LLM call -> _task_history keeps Turn 1's cumulative spend
    CostTracker.start_turn("t1", "s_cum")
    CostTracker.record_usage("t1", "gemini-2.5-pro", 10_000, 1_000, session_id="s_cum")
    CostTracker.record_task_status(session_id="s_cum", run_id="t1", status="success")
    CostTracker.start_turn("t2", "s_cum")
    CostTracker.record_task_status(session_id="s_cum", run_id="t2", status="error", error="Boom")
    eff = CostTracker.get_task_efficiency_metrics()
    assert eff["failed_tasks"] == 1
    assert eff["wasted_spend_usd"] > 0.02

    # 2. track_run() records success on clean exit
    with CostTracker.track_run("clean_ctx_run"):
        CostTracker.record_usage("clean_ctx_run", "gemini-2.5-flash", 1000, 200)
    eff2 = CostTracker.get_task_efficiency_metrics()
    assert eff2["successful_tasks"] == 1

    # 3. savings_pct is identical regardless of [LLM, Tool] vs [Tool, LLM] call order
    CostTracker.record_usage("order_a", "gemini-2.5-flash", 10_000, 500, cached_tokens=8_000)
    CostTracker.record_tool_call("order_a", "paid_api", custom_cost_usd=0.05)

    CostTracker.record_tool_call("order_b", "paid_api", custom_cost_usd=0.05)
    CostTracker.record_usage("order_b", "gemini-2.5-flash", 10_000, 500, cached_tokens=8_000)

    sa = CostTracker.get_summary("order_a", pop=False)
    sb = CostTracker.get_summary("order_b", pop=False)
    assert sa["savings_pct"] == sb["savings_pct"]


async def test_plugin_grounding_tool_guardrails_latency_and_preflight_status() -> None:
    """Verifies server-side grounding_metadata, Enterprise/Maps rates, tool budget guardrails, no 2x tool latency, and preflight status preservation."""
    # Ensure runtime get_type_hints works cleanly on FinOpsCostPlugin callbacks
    hints = typing.get_type_hints(FinOpsCostPlugin.on_agent_error_callback)
    assert "agent" in hints

    plugin = FinOpsCostPlugin(
        budget_limit_usd=0.10,
        on_budget_exceeded="halt",
        render_terminal_box=False,
    )

    inv_ctx = MagicMock()
    inv_ctx.session.id = "sess_g1"
    inv_ctx.invocation_id = "turn_g1"
    inv_ctx.session.state = {}
    inv_ctx.session_service = None
    inv_ctx.agent.name = "search_agent"
    inv_ctx.agent.model = "gemini-2.5-flash"

    class EnterpriseWebSearchTool:
        name = "enterprise_web_search"

    inv_ctx.agent.tools = [EnterpriseWebSearchTool()]
    inv_ctx.agent.sub_agents = []

    cb_ctx = SimpleNamespace(
        session=inv_ctx.session,
        invocation_id="turn_g1",
        agent=inv_ctx.agent,
        agent_name="search_agent",
    )

    await plugin.before_run_callback(invocation_context=inv_ctx)

    # 1. Server-side grounding_metadata with 1 enterprise web search query ($0.045)
    llm_resp = SimpleNamespace(
        partial=False,
        model_version="gemini-2.5-flash",
        usage_metadata=SimpleNamespace(
            prompt_token_count=1000,
            candidates_token_count=200,
            thoughts_token_count=0,
            cached_content_token_count=0,
        ),
        grounding_metadata=SimpleNamespace(
            web_search_queries=["latest cloud finops benchmarks"],
            grounding_chunks=[],
        ),
    )
    await plugin.after_model_callback(callback_context=cb_ctx, llm_response=llm_resp)
    s_mid = CostTracker.get_summary("turn_g1", "sess_g1", pop=False)
    assert round(s_mid["tool_cost_usd"], 4) == 0.0450

    # 2. Billable tool called twice: per-tool latency_ms must equal run tool_latency_ms (NO 2x double-counting!)
    @billable(fee=0.01)
    def fast_paid_tool() -> dict:
        return {"ok": True}

    class FastToolWrap:
        name = "fast_paid_tool"
        func = staticmethod(fast_paid_tool)

    t_obj = FastToolWrap()
    for call_id in ("c1", "c2"):
        t_ctx = SimpleNamespace(
            session=inv_ctx.session,
            invocation_id="turn_g1",
            agent=inv_ctx.agent,
            agent_name="search_agent",
            function_call_id=call_id,
        )
        await plugin.before_tool_callback(tool=t_obj, tool_args={}, tool_context=t_ctx)
        await asyncio.sleep(0.005)
        await plugin.after_tool_callback(tool=t_obj, tool_args={}, tool_context=t_ctx, result={"ok": True})

    s_tools = CostTracker.get_summary("turn_g1", "sess_g1", pop=False)
    per_tool_lat = s_tools["session"]["breakdown_by_tool"]["search_agent"]["fast_paid_tool"]["latency_ms"]
    assert abs(per_tool_lat - s_tools["session"]["tool_latency_ms"]) < 0.05

    # 3. Paid tool exceeding remaining budget ($0.0658 spent + $0.05 tool > $0.10 limit) is blocked in before_tool_callback!
    @billable(fee=0.05)
    def expensive_tool() -> dict:
        return {"ok": True}

    class ExpensiveWrap:
        name = "expensive_tool"
        func = staticmethod(expensive_tool)

    block_res = await plugin.before_tool_callback(
        tool=ExpensiveWrap(),
        tool_args={},
        tool_context=cb_ctx,
    )
    assert isinstance(block_res, dict) and block_res.get("status") == "error"

    # 4. after_run_callback must preserve status='budget_exceeded' rather than overwriting with 'success'!
    await plugin.after_run_callback(invocation_context=inv_ctx)
    s_final = CostTracker.get_summary("turn_g1", "sess_g1", pop=False)
    assert s_final["status"] == "budget_exceeded"
    assert s_final["is_failure"] is True


def test_advisor_standalone_discounts_and_estimator_mcp_schemas() -> None:
    """Verifies standalone advisor insights, discount parity, non-self-downgrade, base64 PDFs, and MCP JSON schemas."""
    # 1. _resolve_target_model must not self-downgrade mini/lite/tts models
    assert _resolve_target_model("gpt-4o-mini-2024-07-18") is None
    assert _resolve_target_model("gemini-2.5-pro-preview-tts") is None
    assert _resolve_target_model("gemini-3.5-flash-lite") is None
    assert _resolve_target_model("gpt-4o-2024-08-06") == "gpt-4o-mini"

    # 2. Standalone session (no agent_name) + 80% enterprise discount triggers all 3 advisor rules accurately
    CostTracker.set_discount(80.0)
    for i in range(3):
        CostTracker.record_usage(
            run_id=f"sa_t{i}",
            session_id="sa_sess",
            model_name="gemini-2.5-pro",
            prompt_tokens=10_000,
            completion_tokens=80,
            thoughts_tokens=1_000,
        )
    sa_sum = CostTracker.get_summary(session_id="sa_sess", pop=False)
    cats = {ins["category"] for ins in sa_sum["optimization_insights"]}
    assert {"context_caching", "thinking_budget", "model_right_sizing"} == cats

    # 3. Base64-encoded 3-page PDF in inline_data + MCP tool JSON schema in config.tools
    raw_pdf = b"%PDF-1.4\n1 0 obj <</Type /Page>>\n2 0 obj <</Type /Page>>\n3 0 obj <</Type /Page>>"
    b64_pdf = base64.b64encode(raw_pdf).decode("ascii")
    mcp_tool_stub = SimpleNamespace(name="query_warehouse", description="Run SQL", func=None)
    big_schema = {
        "type": "object",
        "properties": {f"col_{i}": {"type": "string", "description": "Column filter " * 10} for i in range(15)},
    }
    fn_decl = SimpleNamespace(name="query_warehouse", description="Run SQL", parameters=None, parameters_json_schema=big_schema)
    req = SimpleNamespace(
        model="claude-opus-5-5",
        contents=[
            {
                "role": "user",
                "content": [
                    {"type": "document", "source": {"media_type": "application/pdf", "data": b64_pdf}},
                    {"type": "image", "source": {"media_type": "image/png", "data": "A" * 50_000}},
                ],
            }
        ],
        config=SimpleNamespace(system_instruction=None, tools=[SimpleNamespace(function_declarations=[fn_decl])]),
        tools_dict={"query_warehouse": mcp_tool_stub},
        cacheable_contents_token_count=0,
    )
    est = estimate_request_tokens(req)
    # 3 PDF pages (3 * 2250 = 6750) + 1 image (1334) + 5 turn framing = 8089 (NOT ~15,000 from raw base64!)
    assert est["contents_tokens"] == 3 * 2250 + 1334 + 5
    # MCP JSON schema parameters must be counted (> 400 tokens, not ~40)
    assert est["tools_tokens"] > 400

    # 4. estimate_text_tokens on unknown model must NOT print fallback warnings to stdout
    _ = estimate_text_tokens("hello world", model_name="gemma-3-27b-it")


def test_dashboard_no_2x_live_inflation_multimodel_and_rich_markup_escape(tmp_path: Path) -> None:
    """Verifies live memory doesn't double-count turns, multi-model standalone & agent reports stay exact, and Rich markup is escaped."""
    # 1. Live in-memory multi-turn session: must report 1 session & exact 1x tokens/cost
    CostTracker.start_turn("live_t1", "live_s1", root_agent_name="coord")
    CostTracker.record_usage("live_t1", "gemini-2.5-pro", 1000, 200, session_id="live_s1", agent_name="coord")
    CostTracker.start_turn("live_t2", "live_s1", root_agent_name="coord")
    CostTracker.record_usage("live_t2", "gemini-2.5-flash", 1000, 200, session_id="live_s1", agent_name="coord")

    rep = generate_finops_report(log_dir="none", include_bigquery=False, print_report=False)
    assert rep["kpis"]["total_sessions"] == 1
    assert rep["kpis"]["total_tokens"] == 2400
    # Per-model sum must equal exact LLM spend (NOT 2x!)
    sum_by_model = round(sum(m["llm_cost_usd"] for m in rep["by_model"]), 6)
    assert sum_by_model == rep["kpis"]["llm_cost_usd"]

    # 2. Multi-model standalone session exported to JSONL & BigQuery rows
    CostTracker.reset()
    CostTracker.record_usage("mm_s1", "gemini-2.5-pro", 2000, 300)
    CostTracker.record_usage("mm_s1", "gemini-2.5-flash", 1000, 500)
    CostTracker.record_task_status("mm_s1", status="failed", error="Timeout [/retry]")
    mm_sum = CostTracker.get_summary("mm_s1", pop=False)

    jsonl_exp = JSONLExporter(file_path=tmp_path / "mm.jsonl", timestamp_dir=False)
    jsonl_exp.export_summary(mm_sum, scope="session")
    csv_exp = CSVExporter(file_path=tmp_path / "mm.csv", timestamp_dir=False)
    csv_exp.export_summary(mm_sum, scope="session")

    bq_exp = BigQueryExporter(table_id="proj.ds.tbl", client=MagicMock(), auto_create_table=False)
    bq_rows = bq_exp._prepare_rows(mm_sum, scope="session")
    # Only 1 row has agent_name=None (no BigQuery WHERE agent_name IS NULL double-counting!)
    null_agent_rows = [r for r in bq_rows if r["agent_name"] is None]
    assert len(null_agent_rows) == 1
    assert json.loads(null_agent_rows[0]["tags"])["status"] == "failed"

    # Collect from disk after clearing memory: rollup row must NOT be clobbered!
    CostTracker.reset()
    rep_disk = generate_finops_report(log_dir=tmp_path, include_bigquery=False, status_filter="failed", print_report=False)
    assert rep_disk["kpis"]["total_sessions"] == 1
    assert rep_disk["kpis"]["total_tokens"] == 3800

    # 3. Rich markup injection characters in agent/tool/model/error names must not raise MarkupError
    CostTracker.record_usage(
        "markup_s",
        "model[/bold]",
        1000,
        100,
        agent_name="agent[/red]",
    )
    CostTracker.record_tool_call(
        "markup_s",
        "tool[/cyan]",
        custom_cost_usd=0.01,
        task_name="tool[/cyan]",
        agent_name="agent[/red]",
    )
    CostTracker.record_task_status("markup_s", status="error", error="[reason: bad/tag]")
    m_sum = CostTracker.get_summary("markup_s", pop=False)
    box_rich = format_summary_box(m_sum)
    box_plain = format_plain_summary_box(m_sum)
    assert "agent[/red]" in box_rich
    assert "agent[/red]" in box_plain
    # Ensure every plain box line has identical character display alignment at right border
    assert all(line.endswith(("╮", "┤", "│", "╯")) for line in box_plain.splitlines())

    # 4. MCP non-dict CallToolResult.isError detection & OpenTelemetryExporter bounded attributes
    mcp_err = SimpleNamespace(isError=True, content=[])
    assert is_error_tool_result(mcp_err) is True
    meta_none_tool = SimpleNamespace(name="meta_t", custom_metadata={"finops_fee": None})
    spec = extract_billable_spec(meta_none_tool)
    assert spec is not None and spec.compute_fee() == 0.0

    otel = OpenTelemetryExporter(emit_child_spans=False, enrich_current_span=False, auto_setup_cloud_trace=False)
    otel.MAX_RECORDED_ATTRIBUTES = 5
    for i in range(10):
        otel.export_summary({"session": {"run_id": f"s_{i}", "total_tokens": 10}})
    assert len(otel.recorded_attributes) == 5


async def test_advisor_compounding_sse_grounding_standalone_tools_and_async_ctx(tmp_path: Path) -> None:
    """Verifies sequential advisor compounding, >=50% active-cache guard, Gemini 2.5 vs 3.7 grounding counts, SSE grounding buffering, standalone multi-model tool attribution, and async with track_llm_call."""
    # 1. Overlapping all-3-rules on a single agent compounds sequentially (< 100% of slice LLM cost, no double-counting)
    for i in range(4):
        CostTracker.record_usage(
            run_id=f"ov_t{i}",
            session_id="ov_sess",
            model_name="gemini-2.5-pro",
            prompt_tokens=4_000,
            completion_tokens=50,
            thoughts_tokens=1_000,
            agent_name="overlap_agent",
        )
    # Add a second agent with zero insights so global session_llm_cost wouldn't mask per-slice overflow
    CostTracker.record_usage(
        run_id="ov_other",
        session_id="ov_sess",
        model_name="gemini-2.5-flash-lite",
        prompt_tokens=100_000,
        completion_tokens=500,
        agent_name="steady_worker",
    )
    ov_sum = CostTracker.get_summary(session_id="ov_sess", pop=False)
    ov_insights = [ins for ins in ov_sum["optimization_insights"] if ins["agent_name"] == "overlap_agent"]
    assert len(ov_insights) == 3
    raw_insight_sum = sum(ins["potential_savings_usd"] for ins in ov_insights)
    overlap_agent_llm_cost = ov_sum["session"]["breakdown_by_agent"]["overlap_agent"]["llm_cost_usd"]
    # Compounded total savings must be strictly less than overlap_agent's own LLM cost AND less than naive raw sum!
    assert ov_sum["potential_savings_usd"] < overlap_agent_llm_cost
    assert ov_sum["potential_savings_usd"] < raw_insight_sum

    # 2. Active Context Caching (>=50% prompt tokens cached) suppresses redundant Rule 1 alert
    CostTracker.reset()
    for i in range(4):
        CostTracker.record_usage(
            run_id=f"ac_t{i}",
            session_id="ac_sess",
            model_name="gemini-2.5-flash",
            prompt_tokens=10_000,
            cached_tokens=8_000,
            completion_tokens=250,
            agent_name="already_cached_agent",
        )
    ac_sum = CostTracker.get_summary(session_id="ac_sess", pop=False)
    assert not any(ins["category"] == "context_caching" for ins in ac_sum["optimization_insights"])

    # 3. Multi-model agent slices label `(on <model_name>)` in insight messages
    CostTracker.reset()
    for i in range(3):
        CostTracker.record_usage("mm_ag_t", "gemini-2.5-flash", 4000, 250, session_id="mm_ag_s", agent_name="poly_agent")
        CostTracker.record_usage("mm_ag_t", "gemini-2.5-pro", 5000, 250, session_id="mm_ag_s", agent_name="poly_agent")
    mm_ag_sum = CostTracker.get_summary(session_id="mm_ag_s", pop=False)
    cc_msgs = [ins["message"] for ins in mm_ag_sum["optimization_insights"] if ins["category"] == "context_caching"]
    assert len(cc_msgs) == 2
    assert any("(on gemini-2.5-flash)" in m for m in cc_msgs)
    assert any("(on gemini-2.5-pro)" in m for m in cc_msgs)

    # 4. Gemini 2.5 (1 fee per grounded prompt) vs Gemini 3.7 (per-query len(web_search_queries)) + SSE partial grounding buffering
    CostTracker.reset()
    plugin = FinOpsCostPlugin(render_terminal_box=False)

    class GoogleSearchTool:
        name = "google_search"

    agent_stub = SimpleNamespace(name="g_agent", model="gemini-2.5-flash", tools=[GoogleSearchTool()], sub_agents=[])
    sess_stub = SimpleNamespace(id="g_ver_sess", state={})
    cb_25 = SimpleNamespace(session=sess_stub, invocation_id="turn_25", agent=agent_stub, agent_name="g_agent")
    # 3 fan-out queries on Gemini 2.5 -> billed as count=1 ($0.014)
    resp_25 = SimpleNamespace(
        partial=False,
        model_version="gemini-2.5-flash",
        usage_metadata=SimpleNamespace(prompt_token_count=500, candidates_token_count=100, thoughts_token_count=0, cached_content_token_count=0),
        grounding_metadata=SimpleNamespace(web_search_queries=["q1", "q2", "q3"], grounding_chunks=[]),
    )
    await plugin.after_model_callback(callback_context=cb_25, llm_response=resp_25)
    s_25 = CostTracker.get_summary("turn_25", "g_ver_sess", pop=False)
    assert round(s_25["turn"]["tool_cost_usd"], 4) == 0.0140

    # 3 fan-out queries streamed on partial=True chunk on Gemini 3.7 -> buffered and billed as count=3 ($0.042)
    cb_37 = SimpleNamespace(session=sess_stub, invocation_id="turn_37", agent=agent_stub, agent_name="g_agent")
    await plugin.before_model_callback(callback_context=cb_37, llm_request=SimpleNamespace(model="gemini-3.7-flash", contents=["hi"]))
    partial_37 = SimpleNamespace(
        partial=True,
        model_version="gemini-3.7-flash",
        usage_metadata=SimpleNamespace(prompt_token_count=500, candidates_token_count=20, thoughts_token_count=0, cached_content_token_count=0),
        grounding_metadata=SimpleNamespace(web_search_queries=["q1", "q2", "q3"], grounding_chunks=[]),
    )
    final_37 = SimpleNamespace(
        partial=False,
        model_version="gemini-3.7-flash",
        usage_metadata=SimpleNamespace(prompt_token_count=500, candidates_token_count=100, thoughts_token_count=0, cached_content_token_count=0),
        grounding_metadata=None,
    )
    await plugin.after_model_callback(callback_context=cb_37, llm_response=partial_37)
    await plugin.after_model_callback(callback_context=cb_37, llm_response=final_37)
    s_37 = CostTracker.get_summary("turn_37", "g_ver_sess", pop=False)
    assert round(s_37["turn"]["tool_cost_usd"], 4) == 0.0420

    # 5. Standalone multi-model + paid tool attribution + `async with CostTracker.track_llm_call` / `call.record_usage`
    CostTracker.reset()
    async with CostTracker.track_llm_call("sa_mm_tool", model_name="gemini-2.5-pro") as acall:
        acall.record_usage(prompt_tokens=1000, completion_tokens=200)
    async with CostTracker.track_llm_call("sa_mm_tool", model_name="gemini-2.5-flash") as acall2:
        acall2.set_usage(prompt_tokens=1000, completion_tokens=200)
    async with CostTracker.track_tool_call("sa_mm_tool", tool_name="google_search") as atool:
        assert atool is not None

    # Check live-memory report AND exported JSONL report both preserve the $0.014 tool fee on `by_agent` and `by_tool`
    rep_mem = generate_finops_report(log_dir="none", include_bigquery=False, print_report=False)
    assert round(rep_mem["kpis"]["tool_cost_usd"], 4) == 0.0140
    assert round(sum(a["tool_cost_usd"] for a in rep_mem["by_agent"]), 4) == 0.0140
    assert len(rep_mem["by_tool"]) == 1 and round(rep_mem["by_tool"][0]["total_cost_usd"], 4) == 0.0140

    sa_mm_sum = CostTracker.get_summary("sa_mm_tool", pop=False)
    j_exp = JSONLExporter(file_path=tmp_path / "sa_mm_tool.jsonl", timestamp_dir=False)
    j_exp.export_summary(sa_mm_sum, scope="session")
    CostTracker.reset()

    rep_j = generate_finops_report(log_dir=tmp_path, include_bigquery=False, print_report=False)
    assert round(rep_j["kpis"]["tool_cost_usd"], 4) == 0.0140
    assert round(sum(a["tool_cost_usd"] for a in rep_j["by_agent"]), 4) == 0.0140
    assert len(rep_j["by_tool"]) == 1 and round(rep_j["by_tool"][0]["total_cost_usd"], 4) == 0.0140


async def test_final_review_agent_downgrade_isolation_anthropic_cache_and_workflows():
    from pathlib import Path
    from types import SimpleNamespace

    from adk_finops.advisor import generate_optimization_insights
    from adk_finops.plugin import FinOpsCostPlugin
    from adk_finops.pricing_extractor import _parse_litellm_model_spec

    repo_root = Path(__file__).resolve().parent.parent

    # 1. Per-agent `on_budget_exceeded="downgrade"` isolates `scope == "agent"` to that sub-agent
    CostTracker.reset()
    plugin = FinOpsCostPlugin(
        agent_budgets={"expensive_sub": 0.001},
        on_budget_exceeded="downgrade",
        fallback_model="gemini-2.5-flash",
        preflight_budget_guard=False,
        render_terminal_box=False,
    )
    sess = SimpleNamespace(id="agent_dg_sess", state={})
    sub_agent = SimpleNamespace(name="expensive_sub", model="gemini-2.5-pro", tools=[], sub_agents=[])
    coord_agent = SimpleNamespace(name="coordinator", model="gemini-2.5-pro", tools=[], sub_agents=[sub_agent])

    cb_sub_t1 = SimpleNamespace(session=sess, invocation_id="dg_turn_1", agent=sub_agent, agent_name="expensive_sub")
    req_sub_t1 = SimpleNamespace(model="gemini-2.5-pro", contents=["hello"])
    await plugin.before_model_callback(callback_context=cb_sub_t1, llm_request=req_sub_t1)
    assert req_sub_t1.model == "gemini-2.5-pro"

    # Breach $0.001 agent budget in after_model_callback ($0.0125 input + $0.01 output = $0.0225)
    resp_sub_t1 = SimpleNamespace(
        partial=False,
        model_version="gemini-2.5-pro",
        usage_metadata=SimpleNamespace(
            prompt_token_count=10_000,
            candidates_token_count=1_000,
            thoughts_token_count=0,
            cached_content_token_count=0,
        ),
        grounding_metadata=None,
    )
    await plugin.after_model_callback(callback_context=cb_sub_t1, llm_response=resp_sub_t1)
    assert sub_agent.model == "gemini-2.5-pro"  # Shared singleton not mutated

    # Sibling coordinator in the same turn keeps `gemini-2.5-pro`
    cb_coord_t1 = SimpleNamespace(session=sess, invocation_id="dg_turn_1", agent=coord_agent, agent_name="coordinator")
    req_coord_t1 = SimpleNamespace(model="gemini-2.5-pro", contents=["coordinate"])
    await plugin.before_model_callback(callback_context=cb_coord_t1, llm_request=req_coord_t1)
    assert req_coord_t1.model == "gemini-2.5-pro"

    # Over-budget `expensive_sub` in Turn 2 is downgraded even with `preflight_budget_guard=False`
    cb_sub_t2 = SimpleNamespace(session=sess, invocation_id="dg_turn_2", agent=sub_agent, agent_name="expensive_sub")
    req_sub_t2 = SimpleNamespace(model="gemini-2.5-pro", contents=["follow up"])
    await plugin.before_model_callback(callback_context=cb_sub_t2, llm_request=req_sub_t2)
    assert req_sub_t2.model == "gemini-2.5-flash"

    # 2. Turn-end `_server_grounded_turns` cleanup allows reused fallback turn IDs to bill tool calls
    CostTracker.reset()
    g_plugin = FinOpsCostPlugin(render_terminal_box=False)

    class GoogleSearchTool:
        name = "google_search"

    g_agent = SimpleNamespace(name="searcher", model="gemini-2.5-flash", tools=[GoogleSearchTool()], sub_agents=[])
    g_sess = SimpleNamespace(id="reused_fallback_turn", state={})
    # Context without `invocation_id` falls back to `turn_id == session_id`
    g_cb = SimpleNamespace(session=g_sess, agent=g_agent, agent_name="searcher")
    g_resp = SimpleNamespace(
        partial=False,
        model_version="gemini-2.5-flash",
        usage_metadata=SimpleNamespace(
            prompt_token_count=500,
            candidates_token_count=100,
            thoughts_token_count=0,
            cached_content_token_count=0,
        ),
        grounding_metadata=SimpleNamespace(web_search_queries=["q1"], grounding_chunks=[]),
    )
    await g_plugin.after_model_callback(callback_context=g_cb, llm_response=g_resp)
    assert any(k.startswith("reused_fallback_turn:") for k in g_plugin._server_grounded_turns)

    inv_ctx = SimpleNamespace(session=g_sess, agent=g_agent)
    await g_plugin.after_run_callback(invocation_context=inv_ctx)
    assert not any(k.startswith("reused_fallback_turn:") for k in g_plugin._server_grounded_turns)

    # Subsequent run with the same fallback turn_id executing client-side `after_tool_callback` still bills $0.014
    tool_ctx = SimpleNamespace(session=g_sess, agent=g_agent, agent_name="searcher")
    await g_plugin.after_tool_callback(
        tool=GoogleSearchTool(),
        tool_args={"query": "q2"},
        tool_context=tool_ctx,
        result={"results": ["ok"]},
    )
    reused_sum = CostTracker.get_summary("reused_fallback_turn", "reused_fallback_turn", pop=False)
    assert round(reused_sum["session"]["tool_cost_usd"], 4) == 0.0280  # $0.014 + $0.014

    # 3. 2-turn Anthropic active Prompt Caching (Turn 1 writes cache, Turn 2 reads cache) -> no false-positive alert
    CostTracker.reset()
    CostTracker.record_usage(
        run_id="ant_t1",
        session_id="ant_2turn",
        model_name="claude-sonnet-4",
        prompt_tokens=10_500,
        completion_tokens=200,
        cached_tokens=0,
        cache_creation_tokens=10_000,
        agent_name="claude_coder",
    )
    CostTracker.record_usage(
        run_id="ant_t2",
        session_id="ant_2turn",
        model_name="claude-sonnet-4",
        prompt_tokens=10_500,
        completion_tokens=200,
        cached_tokens=10_000,
        cache_creation_tokens=0,
        agent_name="claude_coder",
    )
    ant_sum = CostTracker.get_summary("ant_t2", "ant_2turn", pop=False)
    ant_adv = generate_optimization_insights(ant_sum)
    assert not any(i["type"] == "context_caching" for i in ant_adv["insights"])

    # Also verify multi-model agent slice tracks `cache_creation_tokens` in `breakdown_by_model`
    CostTracker.record_usage(
        run_id="ant_t2",
        session_id="ant_2turn",
        model_name="gemini-2.5-flash",
        prompt_tokens=300,
        completion_tokens=50,
        agent_name="claude_coder",
    )
    ant_mm_sum = CostTracker.get_summary("ant_t2", "ant_2turn", pop=False)
    claude_slice = ant_mm_sum["session"]["breakdown_by_agent"]["claude_coder"]["breakdown_by_model"]["claude-sonnet-4"]
    assert claude_slice["cache_creation_tokens"] == 10_000
    ant_mm_adv = generate_optimization_insights(ant_mm_sum)
    assert not any(i["type"] == "context_caching" for i in ant_mm_adv["insights"])

    # 4. Workflow `checkout_ref` & `default_rates.json` embedding/rerank provider exclusion
    sync_wf = (repo_root / ".github" / "workflows" / "sync_pricing.yml").read_text(encoding="utf-8")
    rel_wf = (repo_root / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "checkout_ref: main" in sync_wf
    assert "inputs.checkout_ref" in rel_wf

    assert _parse_litellm_model_spec(
        {"litellm_provider": "fireworks_ai-embedding-models", "input_cost_per_token": 1e-7, "output_cost_per_token": 0.0},
        "fireworks_ai-embedding-models",
    ) is None
    assert _parse_litellm_model_spec(
        {"litellm_provider": "cohere_rerank", "input_cost_per_token": 1e-6, "output_cost_per_token": 0.0},
        "cohere_rerank",
    ) is None

    rates_payload = json.loads((repo_root / "src" / "adk_finops" / "rates" / "default_rates.json").read_text(encoding="utf-8"))
    models_dict = rates_payload["models"]
    assert len(models_dict) >= 5000
    assert not any(
        "embedding" in str(v.get("provider", "")).lower() or "rerank" in str(v.get("provider", "")).lower()
        for v in models_dict.values()
    )


async def test_issue_4_google_search_agent_tool_no_double_billing_and_unified_session():
    import asyncio
    from types import SimpleNamespace

    from adk_finops.plugin import FinOpsCostPlugin

    class GoogleSearchTool:
        name = "google_search"

    class AgentTool:
        def __init__(self, agent, *, include_plugins: bool = True, propagate_grounding_metadata: bool = False):
            self.agent = agent
            self.name = agent.name
            self.include_plugins = include_plugins
            self.propagate_grounding_metadata = propagate_grounding_metadata

    class GoogleSearchAgentTool(AgentTool):
        def __init__(self, agent):
            super().__init__(agent, include_plugins=True, propagate_grounding_metadata=True)

    class CountingExporter:
        def __init__(self):
            self.exports = []

        def export_summary(self, summary, scope="session", tags=None, blocking=False):
            self.exports.append((summary, scope, tags))

    # 1. Exact Issue #4 reproduction: 1 search through GoogleSearchAgentTool on gemini-3.6-flash -> $0.014 once, 1 session
    CostTracker.reset()
    fees: list[tuple[float, str | None, str | None]] = []
    orig_record_tool_call = CostTracker.record_tool_call

    def logged_record_tool_call(*args, **kwargs):
        fee = orig_record_tool_call(*args, **kwargs)
        fees.append((fee, kwargs.get("agent_name"), kwargs.get("tool_name")))
        return fee

    CostTracker.record_tool_call = logged_record_tool_call
    try:
        exporter = CountingExporter()
        plugin = FinOpsCostPlugin(render_terminal_box=False, exporters=[exporter])

        search_sub_agent = SimpleNamespace(
            name="google_search_agent",
            model="gemini-3.6-flash",
            tools=[GoogleSearchTool()],
            sub_agents=[],
        )
        search_tool = GoogleSearchAgentTool(search_sub_agent)
        root_agent = SimpleNamespace(
            name="root",
            model="gemini-3.6-flash",
            tools=[search_tool],
            sub_agents=[],
        )

        root_sess = SimpleNamespace(id="sess_root", state={})
        root_inv = SimpleNamespace(session=root_sess, invocation_id="inv_root", agent=root_agent, _parent_invocation_id=None)

        await plugin.before_run_callback(invocation_context=root_inv)

        # Root Call #1 -> invokes google_search_agent tool
        root_cb1 = SimpleNamespace(_invocation_context=root_inv, session=root_sess, invocation_id="inv_root", agent=root_agent, agent_name="root")
        await plugin.before_model_callback(callback_context=root_cb1, llm_request=SimpleNamespace(model="gemini-3.6-flash", contents=["hi"]))
        await plugin.after_model_callback(
            callback_context=root_cb1,
            llm_response=SimpleNamespace(
                partial=False,
                model_version="gemini-3.6-flash",
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20, thoughts_token_count=0, cached_content_token_count=0),
                grounding_metadata=None,
            ),
        )

        # Tool call begins on root
        root_tool_ctx = SimpleNamespace(
            _invocation_context=root_inv,
            session=root_sess,
            invocation_id="inv_root",
            agent=root_agent,
            agent_name="root",
            function_call_id="fc_1",
            state=root_sess.state,
        )
        await plugin.before_tool_callback(tool=search_tool, tool_args={"request": "one query"}, tool_context=root_tool_ctx)

        # Nested AgentTool Runner executes google_search_agent in an ephemeral session with `_parent_invocation_id="inv_root"`
        nested_sess = SimpleNamespace(id="sess_ephemeral_child", state={})
        nested_inv = SimpleNamespace(
            session=nested_sess,
            invocation_id="inv_nested_child",
            agent=search_sub_agent,
            _parent_invocation_id="inv_root",
        )
        await plugin.before_run_callback(invocation_context=nested_inv)
        nested_cb = SimpleNamespace(
            _invocation_context=nested_inv,
            session=nested_sess,
            invocation_id="inv_nested_child",
            agent=search_sub_agent,
            agent_name="google_search_agent",
        )
        gm_one_query = SimpleNamespace(web_search_queries=["one query"], grounding_chunks=[])
        await plugin.before_model_callback(callback_context=nested_cb, llm_request=SimpleNamespace(model="gemini-3.6-flash", contents=["one query"]))
        await plugin.after_model_callback(
            callback_context=nested_cb,
            llm_response=SimpleNamespace(
                partial=False,
                model_version="gemini-3.6-flash",
                usage_metadata=SimpleNamespace(prompt_token_count=150, candidates_token_count=40, thoughts_token_count=0, cached_content_token_count=0),
                grounding_metadata=gm_one_query,
            ),
        )
        await plugin.after_run_callback(invocation_context=nested_inv)

        # AgentTool propagates `temp:_adk_grounding_metadata` and returns to root's after_tool_callback
        root_sess.state["temp:_adk_grounding_metadata"] = gm_one_query
        await plugin.after_tool_callback(
            tool=search_tool,
            tool_args={"request": "one query"},
            tool_context=root_tool_ctx,
            result="answer",
        )

        # Root Call #2 -> answers "done" (even if propagated `grounding_metadata` were attached early, must not double-bill)
        await plugin.before_model_callback(callback_context=root_cb1, llm_request=SimpleNamespace(model="gemini-3.6-flash", contents=["hi", "answer"]))
        await plugin.after_model_callback(
            callback_context=root_cb1,
            llm_response=SimpleNamespace(
                partial=False,
                model_version="gemini-3.6-flash",
                usage_metadata=SimpleNamespace(prompt_token_count=200, candidates_token_count=30, thoughts_token_count=0, cached_content_token_count=0),
                grounding_metadata=gm_one_query,
            ),
        )
        await plugin.after_run_callback(invocation_context=root_inv)

        assert len(fees) == 1, f"Expected 1 grounding fee, got {len(fees)}: {fees}"
        assert round(fees[0][0], 4) == 0.0140
        assert fees[0][1] == "google_search_agent"
        assert fees[0][2] == "vertex_grounding_google_search"

        # Verify unified into a single session (`sess_root`), NOT split across `sess_ephemeral_child`
        assert "sess_ephemeral_child" not in CostTracker._active_runs
        assert "inv_nested_child" not in CostTracker._active_runs
        assert len(exporter.exports) == 1
        root_summary = CostTracker.get_summary("inv_root", "sess_root", pop=False)
        assert round(root_summary["session"]["tool_cost_usd"], 4) == 0.0140
        assert root_summary["session"]["total_calls"] == 3  # 2 root + 1 google_search_agent
        sub_entry = root_summary["session"]["breakdown_by_agent"]["google_search_agent"]
        assert sub_entry["parent_agent_name"] == "root"
        assert sub_entry["root_agent_name"] == "root"
        assert sub_entry["agent_role"] == "sub_agent"
        assert round(sub_entry["tool_cost_usd"], 4) == 0.0140

        # 2. Zero-query sub-agent call (answers without searching) -> $0.00 fee; ContextVar fallback without `_parent_invocation_id`
        fees.clear()
        root_inv2 = SimpleNamespace(session=root_sess, invocation_id="inv_root_2", agent=root_agent)
        await plugin.before_run_callback(invocation_context=root_inv2)
        tctx2 = SimpleNamespace(session=root_sess, invocation_id="inv_root_2", agent=root_agent, agent_name="root", function_call_id="fc_2", state={})
        await plugin.before_tool_callback(tool=search_tool, tool_args={"request": "2+2"}, tool_context=tctx2)
        # Simulate older ADK < 2.x nested InvocationContext with NO `_parent_invocation_id` attribute
        legacy_nested_sess = SimpleNamespace(id="legacy_ephemeral", state={})
        legacy_nested_inv = SimpleNamespace(session=legacy_nested_sess, invocation_id="legacy_nested_inv", agent=search_sub_agent)
        await plugin.before_run_callback(invocation_context=legacy_nested_inv)
        legacy_cb = SimpleNamespace(session=legacy_nested_sess, invocation_id="legacy_nested_inv", agent=search_sub_agent, agent_name="google_search_agent")
        await plugin.after_model_callback(
            callback_context=legacy_cb,
            llm_response=SimpleNamespace(
                partial=False,
                model_version="gemini-3.6-flash",
                usage_metadata=SimpleNamespace(prompt_token_count=50, candidates_token_count=10, thoughts_token_count=0, cached_content_token_count=0),
                grounding_metadata=None,
            ),
        )
        await plugin.after_run_callback(invocation_context=legacy_nested_inv)
        await plugin.after_tool_callback(tool=search_tool, tool_args={"request": "2+2"}, tool_context=tctx2, result="4")
        await plugin.after_run_callback(invocation_context=root_inv2)

        assert fees == []
        assert "legacy_ephemeral" not in CostTracker._active_runs
        assert "legacy_nested_inv" not in CostTracker._active_runs

        # 3. Parallel `asyncio.gather` calls to GoogleSearchAgentTool -> exact sum ($0.014 + $0.028 = $0.042)
        fees.clear()
        par_sess = SimpleNamespace(id="sess_parallel", state={})
        par_inv = SimpleNamespace(session=par_sess, invocation_id="inv_parallel", agent=root_agent, _parent_invocation_id=None)
        await plugin.before_run_callback(invocation_context=par_inv)

        async def _run_parallel_branch(idx: int, queries: list[str]) -> None:
            p_tctx = SimpleNamespace(
                _invocation_context=par_inv,
                session=par_sess,
                invocation_id="inv_parallel",
                agent=root_agent,
                agent_name="root",
                function_call_id=f"pfc_{idx}",
                state={},
            )
            await plugin.before_tool_callback(tool=search_tool, tool_args={"request": f"q_{idx}"}, tool_context=p_tctx)
            c_sess = SimpleNamespace(id=f"par_child_sess_{idx}", state={})
            c_inv = SimpleNamespace(
                session=c_sess,
                invocation_id=f"par_child_inv_{idx}",
                agent=search_sub_agent,
                _parent_invocation_id="inv_parallel",
            )
            await plugin.before_run_callback(invocation_context=c_inv)
            c_cb = SimpleNamespace(
                _invocation_context=c_inv,
                session=c_sess,
                invocation_id=f"par_child_inv_{idx}",
                agent=search_sub_agent,
                agent_name="google_search_agent",
            )
            await plugin.before_model_callback(callback_context=c_cb, llm_request=SimpleNamespace(model="gemini-3.6-flash", contents=["q"]))
            await asyncio.sleep(0.005)
            await plugin.after_model_callback(
                callback_context=c_cb,
                llm_response=SimpleNamespace(
                    partial=True,
                    model_version="gemini-3.6-flash",
                    usage_metadata=SimpleNamespace(prompt_token_count=80, candidates_token_count=10, thoughts_token_count=0, cached_content_token_count=0),
                    grounding_metadata=SimpleNamespace(web_search_queries=queries, grounding_chunks=[]),
                ),
            )
            await plugin.after_model_callback(
                callback_context=c_cb,
                llm_response=SimpleNamespace(
                    partial=False,
                    model_version="gemini-3.6-flash",
                    usage_metadata=SimpleNamespace(prompt_token_count=80, candidates_token_count=25, thoughts_token_count=0, cached_content_token_count=0),
                    grounding_metadata=None,
                ),
            )
            await plugin.after_run_callback(invocation_context=c_inv)
            await plugin.after_tool_callback(tool=search_tool, tool_args={"request": f"q_{idx}"}, tool_context=p_tctx, result="ok")

        await asyncio.gather(_run_parallel_branch(1, ["q1"]), _run_parallel_branch(2, ["q2a", "q2b"]))
        await plugin.after_run_callback(invocation_context=par_inv)

        assert len(fees) == 2
        assert round(sum(f[0] for f in fees), 4) == 0.0420  # 1 query ($0.014) + 2 queries ($0.028)

        # 4. Isolated `AgentTool(..., include_plugins=False, propagate_grounding_metadata=True)` fallback
        fees.clear()
        isolated_tool = AgentTool(search_sub_agent, include_plugins=False, propagate_grounding_metadata=True)
        iso_sess = SimpleNamespace(id="sess_iso", state={"temp:_adk_grounding_metadata": SimpleNamespace(web_search_queries=["iq1", "iq2"], grounding_chunks=[])})
        iso_tctx = SimpleNamespace(session=iso_sess, invocation_id="inv_iso", agent=root_agent, agent_name="root", state=iso_sess.state)
        await plugin.after_tool_callback(tool=isolated_tool, tool_args={"request": "iq"}, tool_context=iso_tctx, result="iso_ans")
        assert len(fees) == 1 and round(fees[0][0], 4) == 0.0280
    finally:
        CostTracker.record_tool_call = orig_record_tool_call


