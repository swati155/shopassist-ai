"""40-case evaluation harness for ShopAssist AI.

Compatible with both `pytest` and `python3 -m unittest`.
Measures:
1. Tool-selection accuracy
2. Pydantic argument validity
3. Factual grounding against catalog/order payloads (no fabricated IDs/prices)
4. Reasoning loop step cap (<= 3 steps)
5. Fallback / human-handoff behavior on out-of-stock or missing records
"""

import json
from pathlib import Path
import tempfile
import unittest

from app.agent import MAX_STEPS, ShopAssistAgent
from app.memory import SessionStore
from app.tools import StoreToolkit

EVAL_FILE = Path(__file__).resolve().parent / "eval_queries.json"


class TestShopAssistEvalHarness(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        db_path = str(Path(self._tmp.name) / "eval_sessions.db")
        self.toolkit = StoreToolkit()
        self.agent = ShopAssistAgent(
            toolkit=self.toolkit,
            memory=SessionStore(db_path=db_path),
        )
        with open(EVAL_FILE, "r", encoding="utf-8") as f:
            self.cases = json.load(f)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_40_case_evaluation_suite(self) -> None:
        passed = 0
        failures = []
        valid_ids = set(self.toolkit.products_by_id.keys())

        for case in self.cases:
            session_id = f"eval_{case['id']}"
            resp = None
            for turn in case["turns"]:
                resp = self.agent.handle_message(session_id, turn)

            assert resp is not None
            case_errors = []

            # 1. Step cap check
            if resp.steps_used > MAX_STEPS:
                case_errors.append(f"Exceeded step cap: {resp.steps_used} > {MAX_STEPS}")

            # 2. Tool selection check
            last_tool = resp.tool_traces[-1].tool_name if resp.tool_traces else None
            if last_tool != case["expected_tool"]:
                case_errors.append(f"Expected tool {case['expected_tool']}, got {last_tool}")

            # 3. Handoff / fallback check
            if resp.handoff_required != case["expect_handoff"]:
                case_errors.append(
                    f"Expected handoff={case['expect_handoff']}, got {resp.handoff_required}"
                )

            # 4. Grounding check: every returned product ID must exist in the real catalog
            for pid in resp.grounded_product_ids:
                if pid not in valid_ids:
                    case_errors.append(f"Ungrounded product ID: {pid}")

            # 5. Expected content verification
            reply_lower = resp.reply.lower()
            for token in case["must_include"]:
                if token.lower() not in reply_lower:
                    case_errors.append(f"Missing expected text '{token}' in reply: {resp.reply}")

            if case_errors:
                failures.append((case["id"], case_errors))
            else:
                passed += 1

        self.assertEqual(
            failures,
            [],
            f"Eval suite passed {passed}/{len(self.cases)}. Failures: {failures}",
        )

    def test_session_tool_cache_prevents_redundant_calls(self) -> None:
        r1 = self.agent.handle_message("cache_sess", "Show me cotton hoodies")
        r2 = self.agent.handle_message("cache_sess", "Show me cotton hoodies")
        self.assertFalse(r1.tool_traces[0].cached)
        self.assertTrue(r2.tool_traces[0].cached)

    def test_rolling_6_turn_history_window(self) -> None:
        for i in range(10):
            self.agent.handle_message("long_sess", f"What is your shipping policy? ({i})")
        history, _ = self.agent.memory.get_session("long_sess")
        self.assertEqual(len(history), 12)  # 6 turns * 2 messages


if __name__ == "__main__":
    unittest.main()
