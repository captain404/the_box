import unittest

from box.config import BoxConfig
from box.drives import DriveBus


class DriveTests(unittest.TestCase):
    def test_rise_and_fire(self):
        bus = DriveBus(BoxConfig())
        for _ in range(10):
            bus.update(2.0)
        self.assertGreater(bus.urgency(), 0.0)
        fired = False
        for _ in range(200):
            bus.update(1.0)
            if bus.should_invoke(bus.drives["metabolism"].h * 0 + 1000.0):
                fired = True
                break
        self.assertTrue(fired)

    def test_satiation_lowers_h(self):
        bus = DriveBus(BoxConfig())
        bus.update(30.0)
        before = bus.drives["metabolism"].h
        bus.satiate("metabolism", 0.8)
        bus.update(1.0)
        self.assertLess(bus.drives["metabolism"].h, before)

    def test_novelty_needs_first_invocation(self):
        bus = DriveBus(BoxConfig())
        bus.notify_novelty()
        self.assertFalse(bus.novelty_open)
        bus.record_invocation(0.0)
        bus.notify_novelty()
        self.assertTrue(bus.novelty_open)

    def test_min_gap(self):
        bus = DriveBus(BoxConfig(min_invoke_gap=30.0))
        bus.drives["metabolism"].h = 1.0
        self.assertTrue(bus.should_invoke(100.0))
        bus.record_invocation(100.0)
        self.assertFalse(bus.should_invoke(110.0))
        self.assertTrue(bus.should_invoke(131.0))


if __name__ == "__main__":
    unittest.main()
