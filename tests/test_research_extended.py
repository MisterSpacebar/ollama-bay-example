"""Phase-4 research adapter and latency/grounding regressions, synthetic data only."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from backend import main
from backend.research import _read_validated_table, query_research


def write(root, rel, rows):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class ExtendedResearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_phase4_policy_filters_exact_and_historical(self):
        write(self.root, "warning_evaluation/policy_scores.csv", [
            {"horizon_days": 1, "cost_ratio": 5, "policy": "do_chrono",
             "n_issue_days": 469, "alerts_per_100": 14.925, "cost_per_100": 32.8},
            {"horizon_days": 3, "cost_ratio": 5, "policy": "do_chrono",
             "n_issue_days": 429, "alerts_per_100": 34.965, "cost_per_100": 65.5},
            {"horizon_days": 1, "cost_ratio": 10, "policy": "clim_chrono",
             "n_issue_days": 469, "alerts_per_100": 66.7, "cost_per_100": 63.8},
        ])
        res = query_research("evaluation_policy_scores", cost_ratio=5, horizon_days=1,
                             policy="do_chrono", root=self.root)
        self.assertEqual(res["n_matching"], 1)
        self.assertEqual(res["rows"][0]["alerts_per_100"], 14.925)
        self.assertEqual(res["forecast_type"], "retrospective_policy_evaluation")
        self.assertIn("policy-evaluable", res["interpretation"])
        with self.assertRaisesRegex(ValueError, "Cost ratio must"):
            query_research("evaluation_policy_scores", cost_ratio=4, root=self.root)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            query_research("evaluation_policy_scores", station="S1", root=self.root)

    def test_episode_summary_and_descriptive_burden(self):
        write(self.root, "warning_evaluation/episode_policy_summary.csv", [
            {"horizon_days": 1, "cost_ratio": 5, "model": "do_history",
             "evaluable_onsets": 48, "det_credited": 0.542,
             "alerts100": 14.925, "clusters100": 9.6, "median_lead": 1},
            {"horizon_days": 3, "cost_ratio": 5, "model": "do_history",
             "evaluable_onsets": 48, "det_credited": 0.792,
             "alerts100": 34.965, "clusters100": 15.4, "median_lead": 2},
        ])
        out = query_research("evaluation_episode_summary", horizon_days=3,
                             cost_ratio=5, model="do_history", root=self.root)
        self.assertEqual(out["n_matching"], 1)
        self.assertEqual(out["rows"][0]["alerts100"], 34.965)

        write(self.root, "warning_evaluation/detection_burden.csv", [
            {"horizon_days": 1, "series": "do_history_risk_ranked",
             "n_issue_days": 469, "alerts_per_100": 10, "detection": 0.46},
            {"horizon_days": 1, "series": "clim_state_every_day",
             "n_issue_days": 469, "alerts_per_100": 100, "detection": 1.0},
        ])
        result = query_research("evaluation_detection_burden",
                                series="do_history_risk_ranked", root=self.root)
        self.assertEqual(result["n_returned"], 1)
        self.assertIn("not a deployable", result["description"].lower())

    def test_markov_metric_filter_and_all_fifteen_tool_rows(self):
        rows = [
            {"block_scheme": ("14d", "28d", "month")[i % 3],
             "metric": f"metric_{i}", "point_estimate": 0.31,
             "ci_lower": 0.24, "ci_upper": 0.39}
            for i in range(15)
        ]
        write(self.root, "episode_dynamics/markov_monte_carlo_summary.csv", rows)
        with patch.dict(os.environ, {"BAY_RESEARCH_OUTPUT_DIR": str(self.root)}):
            text, table = main.execute_research_tool({"artifact": "markov_summary", "limit": 20})
            parsed = json.loads(text)
            self.assertEqual(parsed["n_matching"], 15)
            self.assertEqual(parsed["tool_rows_in_context"], 15)
            self.assertFalse(parsed["model_context_truncated"])
            self.assertEqual(len(parsed["rows"]), 15)
            self.assertEqual(len(table["rows"]), 15)
            one = query_research("markov_summary", metric="metric_0", root=self.root)
            self.assertEqual(one["n_matching"], 1)

    def test_model_context_truncation_is_explicit(self):
        rows = [
            {"block_scheme": "14d", "metric": f"metric_{i}_" + "long" * 120,
             "point_estimate": 0.31, "ci_lower": 0.24, "ci_upper": 0.39}
            for i in range(60)
        ]
        write(self.root, "episode_dynamics/markov_monte_carlo_summary.csv", rows)
        with patch.dict(os.environ, {"BAY_RESEARCH_OUTPUT_DIR": str(self.root)}):
            response, table = main.execute_research_tool({"artifact": "markov_summary", "limit": 60})
        parsed = json.loads(response)
        self.assertTrue(parsed["model_context_truncated"])
        self.assertLess(parsed["tool_rows_in_context"], 60)
        self.assertEqual(len(table["rows"]), 60)
        self.assertIn("narrow filters", parsed["tool_note"])

    def test_cached_csv_reloaded_after_export_changes(self):
        path = write(self.root, "episode_dynamics/markov_monte_carlo_summary.csv", [
            {"block_scheme": "14d", "metric": "risk", "point_estimate": 0.31,
             "ci_lower": 0.24, "ci_upper": 0.39}
        ])
        _read_validated_table.cache_clear()
        with patch("backend.research.pd.read_csv", wraps=pd.read_csv) as loader:
            a = query_research("markov_summary", root=self.root)
            b = query_research("markov_summary", root=self.root)
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(a["file_sha256"], b["file_sha256"])
            pd.DataFrame([{"block_scheme": "14d", "metric": "risk",
                           "point_estimate": 0.35, "ci_lower": 0.24,
                           "ci_upper": 0.39}]).to_csv(path, index=False)
            old = path.stat()
            os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns + 2_000_000_000))
            c = query_research("markov_summary", root=self.root)
            self.assertEqual(loader.call_count, 2)
            self.assertNotEqual(c["file_sha256"], a["file_sha256"])
            self.assertEqual(c["rows"][0]["point_estimate"], 0.35)

    def test_api_cost_filter_and_prompt_is_compact(self):
        write(self.root, "warning_evaluation/policy_scores.csv", [
            {"horizon_days": 1, "cost_ratio": 5, "policy": "do_chrono",
             "n_issue_days": 10, "alerts_per_100": 10, "cost_per_100": 20},
        ])
        with patch.dict(os.environ, {"BAY_RESEARCH_OUTPUT_DIR": str(self.root)}):
            client = TestClient(main.app)
            result = client.post("/api/research/query", json={
                "artifact": "evaluation_policy_scores", "horizon_days": 1,
                "cost_ratio": 5, "policy": "do_chrono"})
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json()["n_returned"], 1)

            seen = {}
            class Msg:
                tool_calls = []
                content = "Historical results only."
            class Response:
                message = Msg()
                prompt_eval_count = 133
                eval_count = 10

            async def fake_chat(*args, **kwargs):
                seen["options"] = kwargs["options"]
                seen["system"] = kwargs["messages"][0]["content"]
                return Response()

            with patch.object(main.client, "chat", side_effect=fake_chat):
                text = client.post("/api/chat", json={
                    "research_only": True, "question": "What does this mean?"}).text
            self.assertIn('"timing"', text)
            self.assertIn('"prompt_eval_count": 133', text)
            self.assertLess(len(seen["system"]), 4000)
            self.assertNotIn("run_pandas_code", seen["system"])
            self.assertEqual(seen["options"]["num_ctx"], main.RESEARCH_CHAT_OPTIONS["num_ctx"])


if __name__ == "__main__":
    unittest.main()
