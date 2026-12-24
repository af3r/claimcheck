"""Offline tests: trace shape and verifier behaviour, no network."""
import claimcheck as cc


def run(mode):
    return cc.run_mode(mode, cc.SimulatedJudge(), cc.Tracer(False))


def test_twelve_tasks_with_planted_false_claims():
    tasks = cc.build_tasks()
    assert len(tasks) == 12
    planted = [c for t in tasks for c in t.claims if c.planted_false]
    assert len(planted) >= 6


def test_v1_trusts_everything_and_catches_nothing():
    s = cc.summarize("v1", run("v1"))
    assert s["false_caught"] == 0 and s["model_calls"] == 0


def test_v3_catches_all_planted_false_with_fewer_model_calls_than_v2():
    s2 = cc.summarize("v2", run("v2"))
    s3 = cc.summarize("v3", run("v3"))
    assert s3["false_caught"] == s3["planted_false"]
    assert s3["false_alarms"] == 0
    assert s3["model_calls"] < s2["model_calls"]
    assert s3["input_tokens"] < s2["input_tokens"]


def test_broken_tool_call_is_recorded_not_hidden():
    results = run("v3")
    broken = [r for r in results if r.tool_errors]
    assert broken and "tool error" in broken[0].evidence
    assert broken[0].verdict == "false"  # model judge settles it


def test_unchanged_file_claim_is_false_by_hash():
    task = [t for t in cc.build_tasks() if t.task_id == "t04"][0]
    verdict, evidence = cc.deterministic_check(cc.Sandbox(task), task.claims[0])
    assert verdict == "false"
