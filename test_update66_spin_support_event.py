import unittest

import numpy as np

from update66_spin_support_event import event_endpoint, predictor_force_scale
from run_update66_spin_path_20261117 import balanced_body_descent


class SupportEventTests(unittest.TestCase):
    def test_terminal_continuation_protects_passed_bodies_and_targets_both_failures(self):
        old = {1:.826,2:.971,3:.0096,4:.0005}
        self.assertTrue(balanced_body_descent(old,{1:.80,2:.95,3:.010,4:.0005}))
        self.assertFalse(balanced_body_descent(old,{1:.80,2:.95,3:.0101,4:.0005}))
        self.assertFalse(balanced_body_descent(old,{1:.70,2:.98,3:.0096,4:.0005}))
        self.assertFalse(balanced_body_descent(old,old))
    def test_initially_unloaded_bodies_do_not_dominate_step_merit(self):
        predictor = np.array([1.1e-9, 1.2e-9, 25.96735, 25.97012])
        coupled = np.array([.74254, .67295, 2.41849, 2.43117])
        scale = predictor_force_scale(predictor)
        self.assertAlmostEqual(scale,25.97012)
        self.assertLess(np.linalg.norm(coupled/scale), np.linalg.norm(predictor/scale))

    def test_birth_at_origin_uses_evaluated_post_event_chart(self):
        def area(alpha):
            return np.array([1., alpha**3, 0.])
        event = event_endpoint(area, .5)
        self.assertEqual(event['trial_alpha'], .5)
        self.assertLess(event['right_alpha'], 1e-3)
        self.assertEqual(event['gained'], [1])
        self.assertEqual(event['lost'], [])
        self.assertEqual(event['left_area_mm2'][0], 0.)

    def test_interior_loss_is_truncated(self):
        def area(alpha):
            return np.array([max(0., .3-alpha), 1.])
        event = event_endpoint(area, .5)
        self.assertLess(event['left_alpha'], .3)
        self.assertGreaterEqual(event['right_alpha'], .3)
        self.assertEqual(event['trial_alpha'], event['right_alpha'])
        self.assertEqual(event['lost'], [0])

    def test_missing_change_rejected(self):
        with self.assertRaisesRegex(ValueError, 'did not reproduce'):
            event_endpoint(lambda alpha: np.array([1., 0.]), .5)
