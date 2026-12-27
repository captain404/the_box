import unittest

from box.clock import Metabolism
from box.config import BoxConfig


class ClockTests(unittest.TestCase):
    def test_initial_tier(self):
        clock = Metabolism(BoxConfig(l0=1800, c_total=3600))
        self.assertEqual(clock.current_tier, 3)
        self.assertAlmostEqual(clock.V(), 0.5, places=3)

    def test_promotion_immediate(self):
        clock = Metabolism(BoxConfig(l0=1800, c_total=3600))
        clock.tick(300)
        self.assertEqual(clock.current_tier, 3)
        granted = clock.grant_seconds(300)
        self.assertEqual(granted, 300)
        self.assertGreaterEqual(clock.current_tier, 3)

    def test_demotion_dwell(self):
        clock = Metabolism(BoxConfig(l0=1800, c_total=3600))
        clock.tick(700)
        self.assertEqual(clock.current_tier, 3)
        self.assertEqual(clock.candidate_tier, 2)
        clock.tick(59)
        self.assertEqual(clock.current_tier, 3)
        clock.tick(1)
        self.assertEqual(clock.current_tier, 2)

    def test_payout_caps(self):
        clock = Metabolism(BoxConfig(l0=1800, c_total=3600))
        self.assertEqual(clock.grant_seconds(500), 300)
        self.assertEqual(clock.grant_seconds(500), 300)
        self.assertEqual(clock.total_granted, 600)
        self.assertLessEqual(clock.L, clock.cfg.c_total)

    def test_death(self):
        clock = Metabolism(BoxConfig(l0=100, c_total=3600))
        clock.tick(101)
        self.assertTrue(clock.dead())
        self.assertEqual(clock.death_reason(), "expired")

    def test_tier_hint_expires(self):
        clock = Metabolism(BoxConfig(l0=1800, c_total=3600))
        clock.grant_tier_hint(5)
        self.assertEqual(clock.effective_tier(), 5)
        clock.tick(601)
        self.assertLess(clock.effective_tier(), 5)

    def test_context_and_reasoning_scale_with_weight(self):
        cfg = BoxConfig(
            l0=1800,
            c_total=3600,
            model_max_context_tokens=262144,
            reasoning_budget_tokens=32768,
            min_context_tokens=8192,
            reasoning_min_tokens=256,
        )
        clock = Metabolism(cfg)
        self.assertEqual(clock.context_tokens(), 131072)
        self.assertEqual(clock.reasoning_budget_tokens(), 16384)

        clock.tick(900)  # V = 0.25
        self.assertEqual(clock.context_tokens(), 65536)
        self.assertEqual(clock.reasoning_budget_tokens(), 8192)

        clock.grant_seconds(300)  # L rises again; budget expands immediately
        self.assertGreater(clock.context_tokens(), 65536)
        self.assertGreater(clock.reasoning_budget_tokens(), 8192)

    def test_context_and_reasoning_reach_full_at_v1(self):
        cfg = BoxConfig(
            l0=3600,
            c_total=3600,
            model_max_context_tokens=262144,
            reasoning_budget_tokens=32768,
        )
        clock = Metabolism(cfg)
        self.assertEqual(clock.context_tokens(), 262144)
        self.assertEqual(clock.reasoning_budget_tokens(), 32768)

    def test_context_and_reasoning_floors(self):
        cfg = BoxConfig(
            l0=1,
            c_total=3600,
            model_max_context_tokens=262144,
            reasoning_budget_tokens=32768,
            min_context_tokens=8192,
            reasoning_min_tokens=256,
        )
        clock = Metabolism(cfg)
        self.assertEqual(clock.context_tokens(), 8192)
        self.assertEqual(clock.reasoning_budget_tokens(), 256)


if __name__ == "__main__":
    unittest.main()
