import json
from unittest.mock import call, patch

from scripts.report_trade_funnel import build_report, collect_local, collect_supabase, render_markdown


def test_supabase_groups_interleaved_rows_and_keeps_single_source_days() -> None:
    first, middle, last = "2026-05-20", "2026-05-21", "2026-05-22"
    events = [
        {"run_date": middle, "event_type": "signal_detected", "details": '{"signal_uid":"a"}'},
        {"run_date": first, "event_type": "execution_failed", "details": '{"reason":"no_contract"}'},
        {"run_date": middle, "event_type": "validation_approved", "details": {"signal_uid": "a"}},
        {"event_type": "signal_detected"},
    ]
    trades = [
        {"run_date": last, "pnl": -10},
        {"run_date": middle, "pnl": 4},
        {"run_date": None, "pnl": 100},
    ]
    with patch("scripts.report_trade_funnel._supabase_rows", side_effect=[events, trades]) as fetch:
        days = collect_supabase(first, last)

    bounds = f"(run_date.gte.{first},run_date.lte.{last})"
    assert fetch.call_args_list == [
        call(
            "llm_advisor_order_events",
            {"select": "run_date,event_ts,event_type,details", "and": bounds},
        ),
        call(
            "llm_advisor_backtest_trades",
            {"select": "run_date,asset_class,qty,entry_price,exit_reason,pnl", "and": bounds},
        ),
    ]
    assert list(days) == [first, middle, last]
    assert days[middle].events == [events[0], events[2]]
    report = build_report(days)
    assert report["days"][0]["failure_reasons"] == {"no_contract": 1}
    assert report["days"][1]["signal_funnel"]["approved"] == 1
    assert report["days"][2]["total_pnl"] == -10
    assert report["total"]["total_pnl"] == -6
    assert report["total"]["trade_count"] == 2
    assert report["total"]["signal_detected"] == 1


def test_collect_local_counts_funnel_failures_exits_and_pnl(tmp_path) -> None:
    processed = tmp_path / "2026-05-22" / "processed"
    processed.mkdir(parents=True)
    events = [
        {"event_type": "signal_detected"},
        {"event_type": "validation_approved"},
        {"event_type": "execution_attempt"},
        {"event_type": "execution_failed", "details": {"reason": "no_contract"}},
        {"event_type": "execution_failed", "details": {"reason": "no_contract"}},
        {"event_type": "validation_rejected", "details": {"reason": "chop"}},
    ]
    (processed / "order_events.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
    )
    (processed / "session_summary.json").write_text(
        json.dumps(
            {
                "trades": [
                    {
                        "asset_class": "option",
                        "qty": 2,
                        "entry_price": 8.0,
                        "exit_reason": "stop_loss",
                        "pnl": -120.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report = build_report(collect_local(tmp_path))
    day = report["days"][0]

    assert day["signal_detected"] == 1
    assert day["validation_approved"] == 1
    assert day["validation_rejected"] == 1
    assert day["execution_attempt"] == 1
    assert day["failure_reasons"] == {"no_contract": 2}
    assert day["exit_reasons"] == {"stop_loss": 1}
    assert day["total_pnl"] == -120.0
    assert day["average_position_size"] == 1600.0


def test_report_uses_signal_outcomes_and_late_session_split(tmp_path) -> None:
    processed = tmp_path / "2026-05-22" / "processed"
    processed.mkdir(parents=True)
    events = [
        {
            "event_type": "signal_detected",
            "ts": "2026-05-22T16:10:00Z",
            "details": {"signal_uid": "sig-1"},
        },
        {
            "event_type": "validation_approved",
            "details": {"signal_uid": "sig-1"},
        },
        {
            "event_type": "max_concurrent_skipped",
            "details": {"signal_uid": "sig-1"},
        },
        {
            "event_type": "max_concurrent_skipped",
            "details": {"signal_uid": "sig-1"},
        },
        {
            "event_type": "signal_outcome",
            "details": {"signal_uid": "sig-1", "outcome": "capacity_expired"},
        },
    ]
    (processed / "order_events.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
    )

    report = build_report(collect_local(tmp_path))
    day = report["days"][0]

    assert day["signal_funnel"]["detected"] == 1
    assert day["signal_funnel"]["capacity_expired"] == 1
    assert day["signal_funnel"]["approved_no_attempt"] == 1
    assert day["signal_funnel"]["session_periods"]["11_to_13"]["detected"] == 1
    rendered = render_markdown(report)
    assert "Approved/no attempt" in rendered
    assert "Late-session signal outcomes" in rendered
