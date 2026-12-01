import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from update66_spin_event_progress import remaining_step, EventProgress, trial_filter
from update66_spin_support_event import resolve_trial_support


class EventProgressTests(unittest.TestCase):
    def test_event_stays_in_same_box_and_does_not_use_ordinary_budget(self):
        progress = EventProgress(16, 1, 2)
        self.assertTrue(progress.next(False, True))
        self.assertTrue(progress.next(True, True))
        self.assertEqual(progress.update, 17)
        self.assertEqual(progress.completed, 0)
        self.assertAlmostEqual(remaining_step([.00019], [.0002], .0002), .05)
        self.assertFalse(progress.next(True, False))
        self.assertEqual(progress.completed, 1)

    def test_event_budget_is_bounded(self):
        progress = EventProgress(16, 2, 1)
        self.assertTrue(progress.next(False, True))
        self.assertFalse(progress.next(True, True))

    def test_rejects_own_force_scale_descent_with_body_or_wrench_worsening(self):
        old = dict(body_residual_L2_N={b: 1. for b in range(1,5)},
                   body_relative={1: .6, 2: .8, 3:.008, 4:.008},
                   body_wrenches={b: [1.]*6 for b in range(1,5)})
        new = dict(body_residual_L2_N={b: .9 for b in range(1,5)},
                   body_relative={1: .5, 2: .7, 3:.007, 4:.007},
                   body_wrenches={b: [.9]*6 for b in range(1,5)})
        self.assertFalse(trial_filter(old, new, 2., 1.))
        new['body_wrenches'][4] = [2.] * 6
        self.assertIn('body4_force_did_not_decrease', trial_filter(old, new, 2., 1.))

    def test_signed_box_uses_inward_motion(self):
        self.assertEqual(remaining_step(np.array([.0002]), np.array([-.0002]), .0002), 1.)

    def test_search_uses_earliest_observed_pair_across_the_four_pair_inventory(self):
        pairs = [(p,) for p in (5,7,9,11)]
        engine = SimpleNamespace(pairs=pairs, ids=np.array([123]), context=SimpleNamespace(parent_id='p'))
        support = {p[0]:np.array([123]) for p in pairs}
        limits = {5:.6, 7:.8, 9:.2, 11:2.}
        def geometry(engine, pair, alpha):
            return dict(nodes=np.array([0]),mass=np.array([max(limits[pair[0]]-alpha,0.)]))
        with patch('update66_spin_support_event.geometry', geometry), patch(
                'update66_spin_support_event.actual_geometry', side_effect=lambda e,f:f), patch(
                'update66_spin_support_event.verify_incoming_history',return_value=None):
            _, _, _, event = resolve_trial_support(engine,5,support,lambda a:a,1.,all_pairs=True)
        self.assertEqual(event['observed_event_pairs'], [9])
        self.assertEqual(event['bracket_material_keys']['lost'], [[9,123]])
        self.assertEqual(event['right_trial_losses']['5'], [])
        self.assertAlmostEqual(event['trial_alpha'], .2, places=3)
