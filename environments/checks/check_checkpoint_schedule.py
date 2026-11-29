"""CPU regressions for explicit nonuniform optimizer checkpoint milestones."""

from types import SimpleNamespace
import unittest

from smd.trainer import checkpoint_due, resolve_checkpoint_iterations


class CheckpointSchedule(unittest.TestCase):
    def test_explicit_milestones_override_periodic_saving(self):
        config = SimpleNamespace(max_iter=89, checkpoint_iterations=[16, 40, 64, 88])
        selected = resolve_checkpoint_iterations(config)
        actual = [step for step in range(1, config.max_iter) if checkpoint_due(step, 10, selected)]
        self.assertEqual(actual, [16, 40, 64, 88])

    def test_legacy_interval_and_explicit_empty_schedule(self):
        selected = resolve_checkpoint_iterations(SimpleNamespace(max_iter=31))
        self.assertEqual([step for step in range(1, 31) if checkpoint_due(step, 10, selected)], [10, 20, 30])
        selected = resolve_checkpoint_iterations(SimpleNamespace(max_iter=31, checkpoint_iterations=[]))
        self.assertFalse(any(checkpoint_due(step, 10, selected) for step in range(1, 31)))

    def test_invalid_or_unreachable_milestones_are_rejected(self):
        for values in ([0], [-1], [True], [1.5], [10], [4, 4], [8, 4]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                resolve_checkpoint_iterations(SimpleNamespace(max_iter=10, checkpoint_iterations=values))


if __name__ == "__main__":
    unittest.main()
