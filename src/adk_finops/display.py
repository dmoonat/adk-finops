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

"""Rich Terminal Summary Box for adk-finops.

Provides gorgeous, color-coded, border-styled terminal summary boxes for:
- Turn & Session token counts and costs
- Context Caching savings & ROI
- Multi-Agent cost attribution
- Model breakdowns (including thinking tokens)
- Budget utilization & circuit breaker status

Supports the 'rich' library with a pure-Python Unicode box fallback.
"""

from __future__ import annotations

import sys
from typing import Any

try:
    from rich.box import ROUNDED, SIMPLE
    from rich.console import Console, Group
    from rich.markup import escape as _escape_markup
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    Console = Any  # type: ignore[misc,assignment]
    Panel = Any  # type: ignore[misc,assignment]

    def _escape_markup(val: str) -> str:
        return val


def _format_tokens(num: int) -> str:
    """Formats integer token counts with commas."""
    return f"{num:,}"


def _format_usd(amount: float) -> str:
    """Formats USD currency to 4 decimal places, or 6 if very small."""
    if amount == 0.0:
        return "$0.00"
    if amount < 0.0001:
        return f"${amount:.6f}"
    return f"${amount:.4f}"


def _format_latency(ms: float) -> str:
    """Formats latency in milliseconds or seconds."""
    if ms <= 0.0:
        return "—"
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    if ms >= 10.0:
        return f"{ms:.0f}ms"
    return f"{ms:.1f}ms"


def _format_tps(tps: float) -> str:
    """Formats token throughput in tokens/sec."""
    if tps <= 0.0:
        return "—"
    return f"{tps:.1f} tok/s"


def _resolve_optimization_insights(
    summary: dict[str, Any],
    show_optimization_insights: bool | None = None,
) -> tuple[list[dict[str, Any]], float, float]:
    """Resolves optimization insights for a summary if the advisor is enabled."""
    if show_optimization_insights is None:
        from .tracker import CostTracker

        show_optimization_insights = CostTracker.is_optimization_advisor_enabled()
    if not show_optimization_insights:
        return [], 0.0, 0.0

    sess_info = summary.get("session", summary)
    insights = sess_info.get("optimization_insights")
    if insights is None:
        insights = summary.get("optimization_insights")
    pot_usd = sess_info.get("potential_savings_usd")
    if pot_usd is None:
        pot_usd = summary.get("potential_savings_usd", 0.0)
    pot_pct = sess_info.get("potential_savings_pct")
    if pot_pct is None:
        pot_pct = summary.get("potential_savings_pct", 0.0)

    if insights is None:
        from .advisor import generate_optimization_insights
        from .tracker import CostTracker

        res = generate_optimization_insights(sess_info, CostTracker.get_registry())
        insights = res["insights"]
        pot_usd = res["potential_savings_usd"]
        pot_pct = res["potential_savings_pct"]

    return list(insights or []), float(pot_usd or 0.0), float(pot_pct or 0.0)


def _extract_tool_breakdown_rows(sess_info: dict[str, Any]) -> list[tuple[str, str, int, float]]:
    """Extracts (agent_name, tool_name, calls, total_cost_usd) rows from session info."""
    rows: list[tuple[str, str, int, float]] = []
    tool_bd = sess_info.get("breakdown_by_tool")
    if isinstance(tool_bd, dict) and tool_bd:
        for a_name, t_map in tool_bd.items():
            if isinstance(t_map, dict):
                for t_name, t_data in t_map.items():
                    if isinstance(t_data, dict):
                        rows.append(
                            (
                                str(a_name),
                                str(t_name),
                                int(t_data.get("calls", 0)),
                                float(t_data.get("total_cost_usd", 0.0)),
                            )
                        )
    else:
        agents = sess_info.get("breakdown_by_agent", {})
        if isinstance(agents, dict):
            for a_name, a_data in agents.items():
                if isinstance(a_data, dict):
                    t_map = a_data.get("tools", {})
                    if isinstance(t_map, dict):
                        for t_name, t_data in t_map.items():
                            if isinstance(t_data, dict):
                                rows.append(
                                    (
                                        str(a_name),
                                        str(t_name),
                                        int(t_data.get("calls", 0)),
                                        float(t_data.get("total_cost_usd", 0.0)),
                                    )
                                )
    return rows


def render_rich_summary(
    summary: dict[str, Any],
    console: Console | None = None,
    show_optimization_insights: bool | None = None,
) -> Panel:
    """Creates a Rich Panel containing formatted tables for the FinOps summary."""
    sess_info = summary.get("session", summary)
    turn_info = summary.get("turn", {})
    budget_info = summary.get("budget", sess_info.get("budget", {}))

    # --- 1. Scope Overview Table ---
    scope_table = Table(box=SIMPLE, show_header=True, header_style="bold cyan", pad_edge=False)
    scope_table.add_column("Scope", style="bold white", no_wrap=True)
    scope_table.add_column("Calls", justify="right", no_wrap=True)
    scope_table.add_column("Tokens", justify="right", no_wrap=True)
    scope_table.add_column("Latency", justify="right", no_wrap=True)
    scope_table.add_column("Throughput", justify="right", no_wrap=True)
    scope_table.add_column("LLM Cost", justify="right", no_wrap=True)
    scope_table.add_column("Tool Fees", justify="right", no_wrap=True)
    scope_table.add_column("Total Cost", justify="right", style="bold yellow", no_wrap=True)

    # Turn row
    if turn_info:
        turn_tok = turn_info.get("total_tokens", 0)
        scope_table.add_row(
            "Current Turn",
            str(turn_info.get("total_calls", 0)),
            _format_tokens(turn_tok),
            _format_latency(float(turn_info.get("latency_ms", 0.0) or 0.0)),
            _format_tps(float(turn_info.get("output_tokens_per_sec", 0.0) or 0.0)),
            _format_usd(turn_info.get("llm_cost_usd", 0.0)),
            _format_usd(turn_info.get("tool_cost_usd", 0.0)),
            _format_usd(turn_info.get("total_cost_usd", 0.0)),
        )

    # Session row
    sess_tok = sess_info.get("total_tokens", 0)
    scope_table.add_row(
        "Session Total",
        str(sess_info.get("total_calls", 0)),
        _format_tokens(sess_tok),
        _format_latency(float(sess_info.get("latency_ms", 0.0) or 0.0)),
        _format_tps(float(sess_info.get("output_tokens_per_sec", 0.0) or 0.0)),
        _format_usd(sess_info.get("llm_cost_usd", 0.0)),
        _format_usd(sess_info.get("tool_cost_usd", 0.0)),
        _format_usd(sess_info.get("total_cost_usd", 0.0)),
        style="bold",
    )

    render_items = [scope_table]

    # --- 1b. Task Outcome & Wasted Spend Status ---
    task_status = sess_info.get("status") or summary.get("status")
    is_failure = sess_info.get("is_failure") or summary.get("is_failure", False)
    task_error = sess_info.get("error") or summary.get("error")
    if task_status and (is_failure or str(task_status).strip().lower() != "pending"):
        status_text = Text()
        if is_failure:
            status_text.append(" ❌ TASK OUTCOME: ", style="bold red")
            status_text.append(f"FAILED ({str(task_status).upper()})", style="bold underline red")
            status_text.append(f" | 💸 Wasted Spend: {_format_usd(sess_info.get('total_cost_usd', 0.0))}", style="bold red")
            if task_error:
                status_text.append(f" ({task_error})", style="italic red")
        else:
            status_text.append(" ✅ TASK OUTCOME: ", style="bold green")
            status_text.append("SUCCESS", style="bold underline green")
            status_text.append(f" | 💰 Effective Spend: {_format_usd(sess_info.get('total_cost_usd', 0.0))}", style="green")
        render_items.append(status_text)

    # --- 2. Context Caching ROI Banner ---
    savings_usd = sess_info.get("savings_usd", 0.0)
    savings_pct = sess_info.get("savings_pct", 0.0)
    gross_usd = sess_info.get("gross_cost_usd", 0.0)
    if savings_usd > 0:
        caching_text = Text()
        caching_text.append(" 💰 Context Caching Savings: ", style="bold green")
        caching_text.append(f"{_format_usd(savings_usd)} saved ", style="bold underline green")
        caching_text.append(f"({savings_pct:.1f}% reduction from {_format_usd(gross_usd)} gross)", style="green")
        render_items.append(caching_text)

    # --- 2b. Latency & Token Throughput Banner ---
    sess_lat_ms = float(sess_info.get("latency_ms", 0.0) or 0.0)
    llm_lat_ms = float(sess_info.get("llm_latency_ms", 0.0) or 0.0)
    tool_lat_ms = float(sess_info.get("tool_latency_ms", 0.0) or 0.0)
    avg_llm_ms = float(sess_info.get("avg_llm_latency_ms", 0.0) or 0.0)
    p95_llm_ms = float(sess_info.get("p95_llm_latency_ms", 0.0) or 0.0)
    avg_ttft_ms = float(sess_info.get("avg_ttft_ms", sess_info.get("ttft_ms", 0.0)) or 0.0)
    out_tps = float(sess_info.get("output_tokens_per_sec", 0.0) or 0.0)
    tot_tps = float(sess_info.get("total_tokens_per_sec", 0.0) or 0.0)
    if sess_lat_ms > 0 or llm_lat_ms > 0 or tool_lat_ms > 0:
        perf_text = Text()
        perf_text.append(" ⚡ Latency & Throughput: ", style="bold cyan")
        p_segments: list[str] = []
        if sess_lat_ms > 0:
            p_segments.append(f"Wall: {_format_latency(sess_lat_ms)}")
        if llm_lat_ms > 0:
            llm_seg = f"LLM: {_format_latency(llm_lat_ms)}"
            if avg_llm_ms > 0:
                llm_seg += f" (avg {_format_latency(avg_llm_ms)}, p95 {_format_latency(p95_llm_ms)})"
            p_segments.append(llm_seg)
        if avg_ttft_ms > 0:
            p_segments.append(f"TTFT: {_format_latency(avg_ttft_ms)}")
        if tool_lat_ms > 0:
            p_segments.append(f"Tools: {_format_latency(tool_lat_ms)}")
        if out_tps > 0:
            p_segments.append(f"Out: {_format_tps(out_tps)}")
        if tot_tps > 0:
            p_segments.append(f"Total: {_format_tps(tot_tps)}")
        perf_text.append(" | ".join(p_segments), style="cyan")
        render_items.append(perf_text)

    # --- 3. Model Breakdown Table ---
    models = sess_info.get("breakdown_by_model", {})
    if models:
        model_table = Table(box=SIMPLE, show_header=True, header_style="bold magenta", pad_edge=False, expand=False)
        model_table.add_column("Model", style="cyan", no_wrap=True)
        model_table.add_column("Calls", justify="right", no_wrap=True)
        model_table.add_column("Tokens (In/Out)", justify="right", no_wrap=True)
        model_table.add_column("Cost (USD)", justify="right", style="bold yellow", no_wrap=True)
        model_table.add_column("Savings", justify="right", style="green", no_wrap=True)

        for m_name, m_data in models.items():
            m_sav = m_data.get("savings_usd", 0.0)
            sav_str = f"{_format_usd(m_sav)} ({m_data.get('savings_pct', 0.0)}%)" if m_sav > 0 else "—"
            prompt_tok = _format_tokens(m_data.get("prompt_tokens", 0))
            out_tok = m_data.get("completion_tokens", 0) + m_data.get("thoughts_tokens", 0)
            th_tok = m_data.get("thoughts_tokens", 0)
            out_str = f"{_format_tokens(out_tok)} ({th_tok} th)" if th_tok > 0 else _format_tokens(out_tok)
            model_table.add_row(
                _escape_markup(str(m_name)),
                str(m_data.get("calls", 0)),
                f"{prompt_tok} / {out_str}",
                _format_usd(m_data.get("total_cost_usd", 0.0)),
                sav_str,
            )
        render_items.append(model_table)

    # --- 4. Multi-Agent Breakdown Table ---
    agents = sess_info.get("breakdown_by_agent", {})
    if len(agents) > 0:
        agent_table = Table(box=SIMPLE, show_header=True, header_style="bold blue", pad_edge=False)
        agent_table.add_column("Agent", style="bold white", no_wrap=True)
        agent_table.add_column("Calls", justify="right", no_wrap=True)
        agent_table.add_column("Tokens", justify="right", no_wrap=True)
        agent_table.add_column("LLM Cost", justify="right", no_wrap=True)
        agent_table.add_column("Tool Fees", justify="right", no_wrap=True)
        agent_table.add_column("Total Cost", justify="right", style="bold yellow", no_wrap=True)

        for a_name, a_data in agents.items():
            llm_c = int(a_data.get("calls", 0) or 0)
            tool_c = int(a_data.get("tool_calls", 0) or 0)
            calls_label = str(llm_c) if (llm_c > 0 or tool_c == 0) else f"0 (+{tool_c}t)"
            agent_table.add_row(
                f"🤖 {_escape_markup(str(a_name))}",
                calls_label,
                _format_tokens(a_data.get("total_tokens", 0)),
                _format_usd(a_data.get("llm_cost_usd", 0.0)),
                _format_usd(a_data.get("tool_cost_usd", 0.0)),
                _format_usd(a_data.get("total_cost_usd", 0.0)),
            )
        render_items.append(agent_table)

    # --- 4b. Tool Cost Breakdown Table (Agent -> Tool -> Calls -> Cost) ---
    tool_rows = _extract_tool_breakdown_rows(sess_info)
    if tool_rows:
        tool_table = Table(box=SIMPLE, show_header=True, header_style="bold green", pad_edge=False)
        tool_table.add_column("Agent", style="bold white", no_wrap=True)
        tool_table.add_column("Tool", style="cyan", no_wrap=True)
        tool_table.add_column("Calls", justify="right", no_wrap=True)
        tool_table.add_column("Tool Cost", justify="right", style="bold yellow", no_wrap=True)

        for a_name, t_name, t_calls, t_cost in tool_rows:
            tool_table.add_row(
                f"🤖 {_escape_markup(str(a_name))}",
                f"🔧 {_escape_markup(str(t_name))}",
                str(t_calls),
                _format_usd(t_cost),
            )
        render_items.append(tool_table)

    # --- 5. Budget Status & Pre-Flight Guard Footer ---
    if budget_info and budget_info.get("budget_limit_usd"):
        b_limit = budget_info.get("budget_limit_usd", 0.0)
        b_curr = budget_info.get("current_cost_usd", 0.0)
        b_pct = budget_info.get("utilization_pct", 0.0)
        b_exceeded = budget_info.get("exceeded", False)

        b_text = Text()
        if b_exceeded:
            b_text.append(" ⚠️  BUDGET EXCEEDED: ", style="bold red")
            b_text.append(f"{_format_usd(b_curr)} / {_format_usd(b_limit)} ({b_pct:.1f}%)", style="bold underline red")
        else:
            b_color = "yellow" if b_pct > 80.0 else "green"
            b_text.append(" 🛡️  Budget Guard: ", style="bold " + b_color)
            b_text.append(f"{_format_usd(b_curr)} / {_format_usd(b_limit)} ({b_pct:.1f}% utilized)", style=b_color)
        render_items.append(b_text)

    pf_blocks = int(sess_info.get("preflight_blocks_count", 0) or 0)
    pf_downgrades = int(sess_info.get("preflight_downgrades_count", 0) or 0)
    pf_avoided_usd = float(sess_info.get("preflight_avoided_cost_usd", 0.0) or 0.0)
    pf_avoided_tok = int(sess_info.get("preflight_avoided_tokens", 0) or 0)
    if pf_blocks > 0 or pf_downgrades > 0:
        pf_text = Text()
        pf_text.append(" 🛑 Pre-Flight Guard: ", style="bold magenta")
        actions_parts = []
        if pf_blocks > 0:
            actions_parts.append(f"{pf_blocks} blocked")
        if pf_downgrades > 0:
            actions_parts.append(f"{pf_downgrades} downgraded")
        pf_text.append(
            f"{', '.join(actions_parts)} | Avoided {_format_usd(pf_avoided_usd)} ({_format_tokens(pf_avoided_tok)} input tokens)",
            style="magenta",
        )
        render_items.append(pf_text)

    # --- 6. Automated FinOps Optimization Advisor ---
    insights, pot_usd, pot_pct = _resolve_optimization_insights(summary, show_optimization_insights)
    if insights:
        icon_map = {
            "context_caching": "⚡",
            "thinking_budget": "🧠",
            "model_right_sizing": "🎯",
        }
        advisor_header = Text()
        advisor_header.append("\n 💡 Optimization Insights ", style="bold yellow")
        if pot_usd > 0:
            advisor_header.append(
                f"(Est. Savings: {_format_usd(pot_usd)} | {pot_pct:.1f}% cut available)",
                style="bold green",
            )
        render_items.append(advisor_header)

        for item in insights:
            cat = item.get("category", "")
            icon = icon_map.get(cat, "•")
            msg = item.get("message", "")
            row_text = Text()
            row_text.append(f"  {icon} ", style="bold cyan")
            row_text.append(msg, style="white")
            render_items.append(row_text)

        disclaimer_text = Text()
        disclaimer_text.append(
            "  ℹ️  Disclaimer: Insights are deterministic hints; validate against your use-case, eval data & business requirements.",
            style="dim italic",
        )
        render_items.append(disclaimer_text)

    panel = Panel(
        Group(*render_items),
        title="[bold cyan]💸 ADK FinOps Cost Summary[/bold cyan]",
        subtitle="[dim]adk-finops • Universal Token & Cost Engine[/dim]",
        box=ROUNDED,
        border_style="cyan",
    )
    return panel


def render_task_efficiency_table(metrics: dict[str, Any], console: Console | None = None) -> Panel:
    """Creates a Rich Panel comparing successful tasks vs failed/wasted agent loops."""
    table = Table(box=SIMPLE, show_header=True, header_style="bold cyan", pad_edge=False)
    table.add_column("Metric", style="bold white", no_wrap=True)
    table.add_column("Successful Tasks", justify="right", style="bold green", no_wrap=True)
    table.add_column("Failed Loops (Wasted)", justify="right", style="bold red", no_wrap=True)
    table.add_column("Total / Impact", justify="right", style="bold yellow", no_wrap=True)

    succ_count = metrics.get("successful_tasks", 0)
    fail_count = metrics.get("failed_tasks", 0)
    total_tasks = metrics.get("total_tasks", 0)
    fail_rate = (fail_count / total_tasks * 100) if total_tasks > 0 else 0.0

    table.add_row(
        "Task Count",
        str(succ_count),
        str(fail_count),
        f"{total_tasks} ({fail_rate:.1f}% fail rate)",
    )

    succ_spend = metrics.get("successful_spend_usd", 0.0)
    wasted_spend = metrics.get("wasted_spend_usd", 0.0)
    total_spend = metrics.get("total_spend_usd", 0.0)
    wasted_pct = metrics.get("wasted_spend_pct", 0.0)

    table.add_row(
        "Total Spend",
        _format_usd(succ_spend),
        _format_usd(wasted_spend),
        f"{_format_usd(total_spend)} ({wasted_pct:.1f}% wasted)",
        style="bold",
    )

    avg_succ = metrics.get("avg_successful_spend_usd", 0.0)
    avg_wasted = metrics.get("avg_wasted_spend_usd", 0.0)
    ratio_str = f"Wasted is {avg_wasted / avg_succ:.1f}x avg success" if avg_succ > 0 and avg_wasted > 0 else "—"

    table.add_row(
        "Avg Spend / Task",
        _format_usd(avg_succ),
        _format_usd(avg_wasted),
        ratio_str,
    )

    succ_tok = metrics.get("successful_tokens", 0)
    wasted_tok = metrics.get("wasted_tokens", 0)
    total_tok = metrics.get("total_tokens", 0)

    table.add_row(
        "Total Tokens",
        _format_tokens(succ_tok),
        _format_tokens(wasted_tok),
        _format_tokens(total_tok),
    )

    render_items = [table]

    # Add efficiency summary text
    eff_text = Text()
    if wasted_spend > 0:
        eff_text.append(" ⚠️  Capital Loss: ", style="bold red")
        eff_text.append(f"{_format_usd(wasted_spend)} ({wasted_pct:.1f}% of total spend) ", style="bold underline red")
        eff_text.append("was burned on uncompleted or failed tasks.", style="red")
        b_limit = metrics.get("budget_limit_usd")
        if b_limit:
            w_b_pct = metrics.get("wasted_of_budget_limit_pct", 0.0)
            u_pct = metrics.get("budget_utilization_pct", 0.0)
            eff_text.append(
                f"\n 🛡️  Budget Context: Total spend is {_format_usd(total_spend)} / {_format_usd(b_limit)} "
                f"({u_pct:.1f}% limit used; waste is {w_b_pct:.2f}% of budget limit).",
                style="dim",
            )
    else:
        eff_text.append(" ✨ 100% Capital Efficiency: No wasted spend recorded across all tasks.", style="bold green")
    render_items.append(eff_text)

    panel = Panel(
        Group(*render_items),
        title="[bold cyan]📊 FinOps Task Efficiency & Wasted Spend Analysis[/bold cyan]",
        subtitle="[dim]adk-finops • Successful vs. Wasted Agent Loops[/dim]",
        box=ROUNDED,
        border_style="cyan",
    )
    return panel


def _visual_width(text: str) -> int:
    """Computes terminal display column width accounting for wide emojis and zero-width variation selectors."""
    import unicodedata

    vis_len = 0
    for ch in text:
        if unicodedata.combining(ch) or ord(ch) == 0xFE0F:
            continue
        elif unicodedata.east_asian_width(ch) in ("W", "F"):
            vis_len += 2
        else:
            vis_len += 1
    return vis_len


def _pad_box_line(text: str, width: int = 76) -> str:
    """Formats a single line inside a `width`-column Unicode box, accounting for wide emoji cells."""
    import unicodedata

    inner_width = width - 4  # "│  " (3) + inner_width + "│" (1) == width
    vis_len = 0
    clipped_chars: list[str] = []
    for ch in text:
        if unicodedata.combining(ch) or ord(ch) == 0xFE0F:
            w = 0
        elif unicodedata.east_asian_width(ch) in ("W", "F"):
            w = 2
        else:
            w = 1
        if vis_len + w > inner_width:
            break
        clipped_chars.append(ch)
        vis_len += w
    pad = max(0, inner_width - vis_len)
    return f"│  {''.join(clipped_chars)}{' ' * pad}│"


def _render_plain_box(title: str, rows: list[str | None], min_width: int = 76) -> str:
    """Renders a dynamically-sized, column-aligned Unicode box that never truncates content lines."""
    max_content = max([_visual_width(title)] + [_visual_width(r) for r in rows if r is not None])
    width = max(min_width, max_content + 5)  # "│  " + content + " │" -> at least 1 trailing space
    inner_width = width - 4
    title_vis = _visual_width(title)
    left_pad = max(0, (inner_width - title_vis) // 2)
    centered_title = (" " * left_pad) + title

    out: list[str] = [
        "╭" + "─" * (width - 2) + "╮",
        _pad_box_line(centered_title, width),
        "├" + "─" * (width - 2) + "┤",
    ]
    for r in rows:
        if r is None:
            out.append("├" + "─" * (width - 2) + "┤")
        else:
            out.append(_pad_box_line(r, width))
    out.append("╰" + "─" * (width - 2) + "╯")
    return "\n".join(out)


def format_plain_summary_box(
    summary: dict[str, Any],
    show_optimization_insights: bool | None = None,
) -> str:
    """Pure-Python Unicode box fallback when 'rich' is not available."""
    import textwrap

    sess_info = summary.get("session", summary)
    turn_info = summary.get("turn", {})
    budget_info = summary.get("budget", sess_info.get("budget", {}))

    rows: list[str | None] = []

    # Metrics
    turn_cost = turn_info.get("total_cost_usd", 0.0)
    turn_tok = turn_info.get("total_tokens", 0)
    sess_cost = sess_info.get("total_cost_usd", 0.0)
    sess_tok = sess_info.get("total_tokens", 0)

    rows.append(
        f"Turn Cost:    {_format_usd(turn_cost):<12}  (Tokens: {_format_tokens(turn_tok):<8} | Calls: {turn_info.get('total_calls', 0)})"
    )
    rows.append(
        f"Session Cost: {_format_usd(sess_cost):<12}  (Tokens: {_format_tokens(sess_tok):<8} | Calls: {sess_info.get('total_calls', 0)})"
    )

    # Task Outcome
    task_status = sess_info.get("status") or summary.get("status")
    is_failure = sess_info.get("is_failure") or summary.get("is_failure", False)
    task_error = sess_info.get("error") or summary.get("error")
    if task_status and (is_failure or str(task_status).strip().lower() != "pending"):
        if is_failure:
            rows.append(f"❌ TASK FAILED (WASTED SPEND): {_format_usd(sess_cost)} wasted")
            if task_error:
                rows.append(f"   Reason: {task_error}")
        else:
            rows.append(f"✅ TASK STATUS: SUCCESS ({_format_usd(sess_cost)} spent)")

    # Savings
    savings = sess_info.get("savings_usd", 0.0)
    if savings > 0:
        pct = sess_info.get("savings_pct", 0.0)
        rows.append(f"💰 Caching Savings: {_format_usd(savings)} ({pct:.1f}% saved via Context Caching)")

    # Latency & Throughput
    sess_lat_ms = float(sess_info.get("latency_ms", 0.0) or 0.0)
    llm_lat_ms = float(sess_info.get("llm_latency_ms", 0.0) or 0.0)
    tool_lat_ms = float(sess_info.get("tool_latency_ms", 0.0) or 0.0)
    out_tps = float(sess_info.get("output_tokens_per_sec", 0.0) or 0.0)
    avg_ttft = float(sess_info.get("avg_ttft_ms", sess_info.get("ttft_ms", 0.0)) or 0.0)
    if sess_lat_ms > 0 or llm_lat_ms > 0 or tool_lat_ms > 0:
        p_parts = [f"Wall: {_format_latency(sess_lat_ms)}"] if sess_lat_ms > 0 else []
        if llm_lat_ms > 0:
            p_parts.append(f"LLM: {_format_latency(llm_lat_ms)}")
        if avg_ttft > 0:
            p_parts.append(f"TTFT: {_format_latency(avg_ttft)}")
        if tool_lat_ms > 0:
            p_parts.append(f"Tools: {_format_latency(tool_lat_ms)}")
        if out_tps > 0:
            p_parts.append(f"Out: {_format_tps(out_tps)}")
        rows.append("⚡ Perf: " + " | ".join(p_parts))

    # Budget & Pre-Flight Guard
    if budget_info and budget_info.get("budget_limit_usd"):
        b_limit = budget_info["budget_limit_usd"]
        b_curr = budget_info.get("current_cost_usd", sess_cost)
        b_pct = budget_info.get("utilization_pct", 0.0)
        tag = "⚠️ EXCEEDED" if budget_info.get("exceeded") else "🛡️ Active"
        rows.append(f"Budget Guard: {tag} ({_format_usd(b_curr)} / {_format_usd(b_limit)} - {b_pct:.1f}%)")

    pf_blocks = int(sess_info.get("preflight_blocks_count", 0) or 0)
    pf_downgrades = int(sess_info.get("preflight_downgrades_count", 0) or 0)
    pf_avoided_usd = float(sess_info.get("preflight_avoided_cost_usd", 0.0) or 0.0)
    pf_avoided_tok = int(sess_info.get("preflight_avoided_tokens", 0) or 0)
    if pf_blocks > 0 or pf_downgrades > 0:
        actions_parts = []
        if pf_blocks > 0:
            actions_parts.append(f"{pf_blocks} blocked")
        if pf_downgrades > 0:
            actions_parts.append(f"{pf_downgrades} downgraded")
        rows.append(
            f"🛑 Pre-Flight Guard: {', '.join(actions_parts)} | Avoided {_format_usd(pf_avoided_usd)} ({_format_tokens(pf_avoided_tok)} tok)"
        )

    # Agents
    agents = sess_info.get("breakdown_by_agent", {})
    if agents:
        rows.append(None)
        rows.append("Agents Breakdown:")
        for a_name, a_data in agents.items():
            a_cost = _format_usd(a_data.get("total_cost_usd", 0.0))
            a_tok = _format_tokens(a_data.get("total_tokens", 0))
            llm_c = int(a_data.get("calls", 0) or 0)
            tool_c = int(a_data.get("tool_calls", 0) or 0)
            calls_str = f"{llm_c} calls" if (llm_c > 0 or tool_c == 0) else f"0 LLM, {tool_c} tool calls"
            rows.append(f"   • {a_name}: {a_cost} ({a_tok} tokens, {calls_str})")

    # Models
    models = sess_info.get("breakdown_by_model", {})
    if models:
        rows.append(None)
        rows.append("Models Breakdown:")
        for m_name, m_data in models.items():
            m_cost = _format_usd(m_data.get("total_cost_usd", 0.0))
            m_tok = _format_tokens(m_data.get("prompt_tokens", 0) + m_data.get("completion_tokens", 0) + m_data.get("thoughts_tokens", 0))
            rows.append(f"   • {m_name}: {m_cost} ({m_tok} tokens, {m_data.get('calls', 0)} calls)")

    # Tools
    tool_rows = _extract_tool_breakdown_rows(sess_info)
    if tool_rows:
        rows.append(None)
        rows.append("Tools Breakdown (Agent -> Tool -> Calls -> Cost):")
        for a_name, t_name, t_calls, t_cost in tool_rows:
            rows.append(f"   • {a_name} -> {t_name}: {t_calls} call(s) ({_format_usd(t_cost)})")

    # Automated FinOps Optimization Advisor
    insights, pot_usd, pot_pct = _resolve_optimization_insights(summary, show_optimization_insights)
    if insights:
        rows.append(None)
        header_txt = (
            f"💡 Optimization Insights (Est. Savings: {_format_usd(pot_usd)} | {pot_pct:.1f}% cut)"
            if pot_usd > 0
            else "💡 Optimization Insights:"
        )
        rows.append(header_txt)
        for item in insights:
            msg = f"• {item.get('message', '')}"
            for wrapped in textwrap.wrap(msg, width=70, subsequent_indent="  "):
                rows.append(wrapped)
        disc_msg = "ℹ️ Disclaimer: Deterministic hints only; validate with use-case, eval data & business requirements."
        for wrapped in textwrap.wrap(disc_msg, width=70, subsequent_indent="   "):
            rows.append(wrapped)

    return _render_plain_box("💸 ADK FinOps Cost Summary", rows, min_width=76)


def format_plain_task_efficiency(metrics: dict[str, Any]) -> str:
    """Pure-Python Unicode box fallback for Task Efficiency Analysis."""
    rows: list[str | None] = []

    succ_count = metrics.get("successful_tasks", 0)
    fail_count = metrics.get("failed_tasks", 0)
    total_tasks = metrics.get("total_tasks", 0)
    fail_rate = (fail_count / total_tasks * 100) if total_tasks > 0 else 0.0

    rows.append(f"Tasks:        Successful: {succ_count:<4} | Failed: {fail_count:<4} | Total: {total_tasks} ({fail_rate:.1f}% fail)")

    succ_spend = metrics.get("successful_spend_usd", 0.0)
    wasted_spend = metrics.get("wasted_spend_usd", 0.0)
    wasted_pct = metrics.get("wasted_spend_pct", 0.0)

    rows.append(f"Total Spend:  Success: {_format_usd(succ_spend):<10} | Wasted: {_format_usd(wasted_spend):<10} ({wasted_pct:.1f}% wasted)")

    avg_succ = metrics.get("avg_successful_spend_usd", 0.0)
    avg_wasted = metrics.get("avg_wasted_spend_usd", 0.0)
    ratio_str = f"{avg_wasted / avg_succ:.1f}x" if avg_succ > 0 and avg_wasted > 0 else "—"

    rows.append(f"Avg / Task:   Success: {_format_usd(avg_succ):<10} | Wasted: {_format_usd(avg_wasted):<10} (Wasted is {ratio_str})")

    succ_tok = metrics.get("successful_tokens", 0)
    wasted_tok = metrics.get("wasted_tokens", 0)
    rows.append(f"Tokens:       Success: {_format_tokens(succ_tok):<10} | Wasted: {_format_tokens(wasted_tok):<10}")

    rows.append(None)
    if wasted_spend > 0:
        rows.append(f"⚠️ Capital Loss: {_format_usd(wasted_spend)} ({wasted_pct:.1f}% of total spend) burned on failed tasks")
        b_limit = metrics.get("budget_limit_usd")
        if b_limit:
            w_b_pct = metrics.get("wasted_of_budget_limit_pct", 0.0)
            u_pct = metrics.get("budget_utilization_pct", 0.0)
            rows.append(f"   Budget Context: Waste is {w_b_pct:.2f}% of {_format_usd(b_limit)} limit ({u_pct:.1f}% used)")
    else:
        rows.append("✨ 100% Capital Efficiency: No wasted spend recorded.")

    return _render_plain_box("📊 FinOps Task Efficiency & Wasted Spend Analysis", rows, min_width=76)


def format_summary_box(
    summary: dict[str, Any],
    show_optimization_insights: bool | None = None,
) -> str:
    """Formats the summary as a string box (Rich ANSI or Unicode plain text)."""
    if HAS_RICH:
        console = Console(record=True, width=80)
        panel = render_rich_summary(
            summary,
            console=console,
            show_optimization_insights=show_optimization_insights,
        )
        console.print(panel)
        return console.export_text(clear=True)
    return format_plain_summary_box(
        summary,
        show_optimization_insights=show_optimization_insights,
    )


def print_summary(
    summary: dict[str, Any] | None = None,
    run_id: str | None = None,
    session_id: str | None = None,
    console: Console | None = None,
    show_optimization_insights: bool | None = None,
) -> None:
    """Prints a beautiful summary box to the terminal using Rich or Unicode fallback."""
    if summary is None:
        from .tracker import CostTracker
        summary = CostTracker.get_summary(run_id=run_id, session_id=session_id, pop=False)

    if not summary:
        print("[FinOps] No cost data recorded.")
        return

    if HAS_RICH:
        c = console or Console()
        panel = render_rich_summary(
            summary,
            console=c,
            show_optimization_insights=show_optimization_insights,
        )
        c.print(panel)
    else:
        print(
            format_plain_summary_box(
                summary,
                show_optimization_insights=show_optimization_insights,
            )
        )


def print_task_efficiency_summary(
    metrics: dict[str, Any] | None = None,
    console: Console | None = None,
) -> None:
    """Prints a comparative table of successful tasks vs. wasted/failed agent loops."""
    if metrics is None:
        from .tracker import CostTracker
        metrics = CostTracker.get_task_efficiency_metrics()

    if not metrics or metrics.get("total_tasks", 0) == 0:
        print("[FinOps] No task history recorded for efficiency analysis.")
        return

    if HAS_RICH:
        c = console or Console()
        panel = render_task_efficiency_table(metrics, console=c)
        c.print(panel)
    else:
        print(format_plain_task_efficiency(metrics))

