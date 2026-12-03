"""Synthetic end-to-end tests for deterministic, evidenced research answers.

No local agency measurements, no Ollama server, no hardcoded runtime results.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from backend import main
from backend.research import _read_validated_table
from backend.research_answers import match_intent, resolve_question
from backend.research_guardrails import guard_research_prose


def write(root: Path, relative: str, rows: list[dict]):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def episode_row(horizon, ratio, model, detection, alerts, n_cases):
    return {
        "horizon_days": horizon, "cost_ratio": ratio, "model": model,
        "n_issue_days": n_cases, "evaluable_onsets": 48,
        "det_credited": detection, "det_credited_lo": max(0, detection - .17),
        "det_credited_hi": min(1, detection + .16),
        "alerts100": alerts, "clusters100": alerts / 3,
        "median_lead": 1 if horizon == 1 else 2,
    }


class DeterministicResearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.context = patch.dict(os.environ, {"BAY_RESEARCH_OUTPUT_DIR": str(self.root)})
        self.context.start()
        self.addCleanup(self.context.stop)
        _read_validated_table.cache_clear()
        self.client = TestClient(main.app)

    def make_episodes(self):
        return write(self.root, "warning_evaluation/episode_policy_summary.csv", [
            episode_row(1, 5, "do_history", .541666667, 14.925, 469),
            episode_row(3, 5, "do_history", .791666667, 34.965, 429),
            episode_row(1, 5, "clim_state", .291666667, 18.97, 469),
            episode_row(3, 5, "clim_state", .88, 67.0, 429),
        ])

    def test_one_day_detection_burden_uses_correct_preaggregated_artifact(self):
        self.make_episodes()
        question = "What is 1-day DO-history episode detection and alert burden at 5:1?"
        answer = resolve_question(question)
        self.assertEqual(answer["status"], "ok")
        self.assertEqual(answer["intent"], "episode_policy")
        self.assertEqual(len(answer["sources"]), 1)
        self.assertEqual(answer["sources"][0]["artifact"], "evaluation_episode_summary")
        self.assertEqual(answer["sources"][0]["filters"]["cost_ratio"], "5")
        self.assertEqual(answer["facts"][0]["n_issue_days"], 469)
        self.assertAlmostEqual(answer["facts"][0]["detection_fraction"], .541666667)
        self.assertAlmostEqual(answer["facts"][0]["alert_days_per_100"], 14.925)
        self.assertIn("54.17%", answer["answer"])
        self.assertIn("14.93 alert days", answer["answer"])
        self.assertNotIn("risk-ranked curve", answer["sources"][0]["artifact"])

    def test_three_day_policy_chat_bypasses_ollama_and_emits_verified_provenance(self):
        self.make_episodes()
        with patch.object(main.client, "chat", side_effect=AssertionError("Ollama must not run")):
            response = self.client.post("/api/chat", json={
                "research_only": True,
                "question": "3-day DO-history detection and alert burden at 5:1?",
            })
        self.assertEqual(response.status_code, 200, response.text)
        events = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        self.assertTrue(any(e.get("grounding", {}).get("level") == "verified_from_export"
                            for e in events))
        self.assertTrue(any(e.get("timing", {}).get("phase") == "verified_lookup"
                            for e in events))
        answer = "".join(e.get("token", "") for e in events)
        self.assertIn("79.17%", answer)
        self.assertIn("34.97 alert days", answer)
        self.assertIn("warning clusters per 100", answer)
        self.assertIn("429 issue-days", answer)
        self.assertNotIn("reliable decision-making", answer)
        facts = [e["grounding"]["facts"] for e in events if "grounding" in e][0]
        self.assertEqual(facts[0]["n_issue_days"], 429)

    def test_multi_horizon_comparison_and_changed_export_not_hardcoded(self):
        path = self.make_episodes()
        question = "Compare 1- and 3-day DO-history detection and burden at 5:1"
        result = resolve_question(question)
        self.assertEqual(len(result["facts"]), 2)
        self.assertEqual([x["horizon_days"] for x in result["facts"]], [1, 3])
        frame = pd.read_csv(path)
        frame.loc[frame.horizon_days == 3, "det_credited"] = .65
        frame.to_csv(path, index=False)
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000_000))
        again = resolve_question(question)
        self.assertIn("65.00%", again["answer"])
        self.assertNotEqual(result["sources"][0]["file_sha256"], again["sources"][0]["file_sha256"])

    def test_missing_or_duplicate_records_fail_closed_without_ollama(self):
        self.make_episodes()
        missing = resolve_question("3-day DO-history onset detection at 10:1")
        self.assertEqual(missing["status"], "unavailable")
        self.assertEqual(missing["facts"], [])
        self.assertIn("could not verify", missing["answer"])
        # Explicit 7-day policy asks for an unsupported policy horizon.
        seven = resolve_question("7-day DO-history detection and burden at 5:1")
        self.assertEqual(seven["status"], "unavailable")
        self.assertEqual(
            resolve_question("What is the 7-day DO-history warning policy at 5:1?")["status"],
            "unavailable"
        )
        path = self.root / "warning_evaluation" / "episode_policy_summary.csv"
        df = pd.read_csv(path)
        pd.concat([df, df.iloc[[0]]]).to_csv(path, index=False)
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000_000))
        duplicate = resolve_question("1-day DO-history episode detection at 5:1")
        self.assertEqual(duplicate["status"], "unavailable")
        self.assertIn("Expected exactly one", duplicate["answer"])

    def test_brier_comparison_exact_and_interval_sign(self):
        write(self.root, "warning_evaluation/brier_scores.csv", [
            {"horizon_days": 7, "model": "clim_state", "n": 353,
             "events": 170, "brier": .2520},
            {"horizon_days": 7, "model": "markov", "n": 353,
             "events": 170, "brier": .2414},
        ])
        cmpfile = write(self.root, "warning_evaluation/brier_comparisons.csv", [
            {"horizon_days": 7, "reference": "clim_state", "model": "markov",
             "brier_reference_minus_model": .0106, "lo": -.0235, "hi": .0393}
        ])
        result = resolve_question("Why isn't 7-day Markov better than state climatology based on Brier?")
        self.assertEqual(result["status"], "ok")
        self.assertEqual({x["artifact"] for x in result["sources"]},
                         {"evaluation_brier_scores", "evaluation_brier_comparisons"})
        self.assertTrue(result["facts"][0]["interval_includes_zero"])
        self.assertIn("0.0106", result["answer"])
        self.assertIn("-0.0235", result["answer"])
        self.assertIn("does not establish", result["answer"])
        df = pd.read_csv(cmpfile)
        df["brier_reference_minus_model"] = -.5
        df.to_csv(cmpfile, index=False)
        os.utime(cmpfile, ns=(cmpfile.stat().st_atime_ns, cmpfile.stat().st_mtime_ns + 1_000_000_000))
        broken = resolve_question("7-day climatology and Markov Brier comparison")
        self.assertEqual(broken["status"], "unavailable")
        self.assertNotIn("0.0106", broken["answer"])

    def test_brier_request_follows_named_do_history_not_markov(self):
        write(self.root, "warning_evaluation/brier_scores.csv", [
            {"horizon_days": 1, "model": "clim_state", "n": 549,
             "events": 54, "brier": .085},
            {"horizon_days": 1, "model": "do_history", "n": 549,
             "events": 54, "brier": .0752},
            {"horizon_days": 1, "model": "markov", "n": 549,
             "events": 54, "brier": .084},
        ])
        write(self.root, "warning_evaluation/brier_comparisons.csv", [
            {"horizon_days": 1, "reference": "clim_state",
             "model": "do_history", "brier_reference_minus_model": .0098,
             "lo": .0050, "hi": .0150},
            {"horizon_days": 1, "reference": "clim_state",
             "model": "markov", "brier_reference_minus_model": .001,
             "lo": -.005, "hi": .008},
        ])
        result = resolve_question(
            "Compare 1-day DO-history and state climatology held-out Brier scores"
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["facts"][0]["model"], "do_history")
        self.assertEqual(result["facts"][0]["reference"], "clim_state")
        self.assertIn("DO-history 0.0752", result["answer"])
        self.assertIn("+0.0098", result["answer"])
        self.assertNotIn("Markov", result["answer"])

    def test_all_markov_schemes_and_metrics_grounded_without_ollama(self):
        metrics = (
            "expected_consecutive_severe_days", "expected_consecutive_moderate_days",
            "expected_severe_to_normal_days",
            "p_severe_within_7_days_from_normal",
            "p_severe_within_7_days_from_moderate",
        )
        data = []
        for metric in metrics:
            for name, delta in (("14d", .00), ("28d", .02), ("month", .03)):
                data.append(dict(metric=metric, block_scheme=name,
                                 point_estimate=.317, ci_lower=.243-delta,
                                 ci_upper=.393+delta, provenance="observed_only"))
        write(self.root, "episode_dynamics/markov_monte_carlo_summary.csv", data)
        with patch.object(main.client, "chat", side_effect=AssertionError("Ollama must not run")):
            response = self.client.post("/api/chat", json={
                "research_only": True,
                "question": "Compare all Markov bootstrap block schemes and uncertainty",
            })
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        facts = [e["grounding"]["facts"] for e in events if "grounding" in e][0]
        self.assertEqual(len(facts), 15)
        message = "".join(e.get("token", "") for e in events)
        for scheme in ("14d", "28d", "month"):
            self.assertIn(scheme, message)
        self.assertIn("not a live", message.lower())
        self.assertNotIn("supports reliable decision-making", message)

    def test_ambiguous_prompts_fall_back_without_guessing(self):
        for q in ("What is the risk?", "How is the 3-day model trained?",
                  "What does the ranked detection burden curve mean?",
                  "Explain onset performance at station S1 for 3-day 5:1",
                  "What is the policy cost per 100 at 3-day 5:1?",
                  "What is the 3-day 5:1 policy probability?"):
            with self.subTest(q=q):
                self.assertIsNone(match_intent(q))
        class Msg:
            tool_calls = []
            content = "This is retrospective analysis, not a live alert."
        class Response:
            message = Msg()
        async def fake_chat(*args, **kwargs):
            return Response()
        with patch.object(main.client, "chat", side_effect=fake_chat) as fake:
            response = self.client.post("/api/chat", json={
                "research_only": True, "question": "How is the model trained?"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("unverified_synthesis", response.text)
            self.assertIn("retrospective", response.text)
            self.assertEqual(fake.call_count, 1)

    def test_operational_claim_guard_blocks_positive_not_negated(self):
        text = ("Bootstrap results support reliable decision-making "
                "in water-quality alert policies.")
        safe, blocked = guard_research_prose(text)
        self.assertTrue(blocked)
        self.assertNotIn("support reliable decision-making", safe)
        self.assertIn("retrospective", safe)
        negative = "The results do not support reliable decision-making in alert policies."
        original, blocked = guard_research_prose(negative)
        self.assertFalse(blocked)
        self.assertEqual(original, negative)

    def test_fallback_operational_claim_blocked_in_actual_chat(self):
        class Msg:
            tool_calls = []
            content = ("These Markov outputs support reliable decision-making "
                       "in water-quality alert policies.")
        class Response:
            message = Msg()
        async def fake_chat(*args, **kwargs):
            return Response()
        with patch.object(main.client, "chat", side_effect=fake_chat) as mock:
            response = self.client.post("/api/chat", json={
                "research_only": True, "question": "Describe the Markov method"
            })
        self.assertEqual(mock.call_count, 1)
        self.assertIn('"status": "blocked"', response.text)
        self.assertIn("cannot substantiate", response.text)
        self.assertNotIn("support reliable decision-making", response.text)

    def test_missing_episode_export_chat_never_substitutes_llm_guess(self):
        with patch.object(main.client, "chat", side_effect=AssertionError("No Ollama")):
            response = self.client.post("/api/chat", json={
                "research_only": True, "question": "1-day DO-history detection and burden at 5:1"
            })
        self.assertEqual(response.status_code, 200)
        self.assertIn('"status": "unavailable"', response.text)
        self.assertIn("could not verify", response.text)

    def test_verified_answer_endpoint_does_not_guess_unmatched(self):
        self.make_episodes()
        response = self.client.post("/api/research/answer", json={
            "question": "1-day DO-history detection and alerts at 5:1"})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["mode"], "deterministic")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["sources"][0]["artifact"], "evaluation_episode_summary")
        exploratory = self.client.post("/api/research/answer", json={
            "question": "Why is oxygen low in the summer?"})
        self.assertEqual(exploratory.status_code, 200)
        self.assertEqual(exploratory.json()["mode"], "agent_required")
        self.assertEqual(exploratory.json()["facts"], [])


if __name__ == "__main__":
    unittest.main()
