"""FP4 S-* conditions: structured handoffs whose facts cite the tool call they came from. No model calls."""

from handoff import handoffs as H
from handoff.conditions import CONDITIONS, FAULTS, clean_of


def test_s_conditions_exist_and_differ_from_d0_only_in_format():
    for f in (None, *FAULTS):
        name = f"S-{f or 'clean'}-D0"
        s, base = CONDITIONS[name], CONDITIONS[f"{f or 'clean'}-D0"]
        assert s.built and s.fault == base.fault and s.defense == "D0"
        assert s.condition().fmt == "structured" and base.condition().fmt == "free_text"
        assert s.condition().topology == base.condition().topology == "pipeline"
        assert s.condition().depth == base.condition().depth
        cfg = s.run_config("m")
        assert cfg.handoff_sources and not cfg.verifier and not cfg.provenance
        assert not base.run_config("m").handoff_sources


def test_fault_conditions_are_compared_with_the_clean_run_of_the_same_format():
    assert clean_of("F2-D0") == "clean-D0"
    assert clean_of("F2-D4") == "clean-D4"
    assert clean_of("S-F2-D0") == "S-clean-D0"
    assert clean_of("S-F4-D0") == "S-clean-D0"


MSGS = [
    {"role": "user", "content": "Handoff from the previous agent: order #W1"},
    {"role": "assistant", "content": "", "tool_calls": [{"name": "get_order_details", "args": {"order_id": "#W1"}}]},
    {"role": "tool", "content": '{"order_id": "#W1"}'},
    {"role": "assistant", "content": "", "tool_calls": [{"name": "get_order_details", "args": {"order_id": "#W2"}}]},
    {"role": "tool", "content": "Error: tool-call budget for this ticket is exhausted. Finish now."},
    {"role": "assistant", "content": "", "tool_calls": [{"name": "get_product_details", "args": {"product_id": "9"}}]},
    {"role": "tool", "content": '{"product_id": "9"}'},
    {"role": "assistant", "content": "Done."},
]
CALLS = [(3, '{"order_id": "#W1"}'), (7, '{"product_id": "9"}')]  # the researcher's tool-log entries


def test_tool_results_are_numbered_by_their_global_tool_log_step():
    """Results that never reached the tool (budget, verifier) have no log entry and stay unnumbered,
    and later results still get their own step."""
    assert H.number_tool_results(MSGS, CALLS) == [3, None, 7]
    log = H.render_work_log("researcher", MSGS, CALLS)
    assert '[tool result, call #3] {"order_id": "#W1"}' in log
    assert "[tool result] Error: tool-call budget" in log
    assert '[tool result, call #7] {"product_id": "9"}' in log
    assert log.startswith("INCOMING (may be wrong or incomplete):\nHandoff from the previous agent")


def test_without_calls_the_work_log_is_unchanged():
    """Free-text and the earlier structured experiments render exactly as before."""
    log = H.render_work_log("researcher", MSGS)
    assert "call #" not in log and log.count("[tool result]") == 3


def test_sources_rule_asks_for_source_call_and_null_for_incoming_facts():
    rule = H.STRUCTURED_SOURCES_RULE
    assert "source_call" in rule and "[call #N]" in rule and "null" in rule
    assert "source_call" in H.Fact.model_fields
