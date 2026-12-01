import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from update66_spin_batch_events import bracket_path, scaled_kkt_probe


class BatchEventTests(unittest.TestCase):
    def test_birth_stops_at_verified_right_endpoint_and_unknown_history_rejects(self):
        from update66_spin_batch_events import bounded_ray, BatchRejected, trial_engine
        original = SimpleNamespace(ids=np.array([10, 11]), pairs=[(9,)],
            context=SimpleNamespace(parent_id='old', _seeded_keys=set()))
        def geometry(engine, pair, alpha):
            return dict(nodes=np.array([0, 1]), mass=np.array([1., max(0.,alpha-.4)]))
        def evaluate(point, keys, support, folder):
            folder.mkdir()
            if 11 in support[9]:
                self.assertIn((9,11), isolated.context._seeded_keys)
            return {}
        def register(engine, pair, keys):
            self.assertEqual(keys.tolist(), [[9,11]])
            engine.context._seeded_keys.add((9,11))
            return dict(parent_id='old')
        def force_limit(engine,left,right,left_dir,right_dir,event,g):
            (right_dir/'event_force_limit.json').write_text(json.dumps(dict(disappearing=[])))
        with TemporaryDirectory() as tmp, patch('update66_spin_batch_events.geometry',geometry), \
                patch('update66_spin_batch_events.actual_geometry',lambda e,p:p), \
                patch('update66_spin_batch_events.verify_loss_endpoint',force_limit), \
                patch('audit_update66_spin_support_nodes.audit_changed_nodes'):
            def replay(folder):
                return bounded_ray(isolated,lambda a:a,1.,[],{9:np.array([10])},{},
                    Path(tmp)/folder,evaluate,lambda *a,**k:{},lambda f:False,
                    lambda a,b:False,lambda p:True,lambda *a,**k:None,roundoff_force_N=1e-16)
            isolated = trial_engine(original)
            with patch('update66_spin_batch_events.verify_incoming_history',register):
                point,_,_,_,events = replay('verified')
            self.assertLess(point,.401)
            self.assertGreater(point,.4)
            self.assertEqual(events[-1]['birth_history'][0]['node'],11)
            self.assertFalse(original.context._seeded_keys)
            isolated = trial_engine(original)
            with patch('update66_spin_batch_events.verify_incoming_history',side_effect=ValueError('unverified')):
                with self.assertRaisesRegex(BatchRejected,'Pair 9, node 11'):
                    replay('unknown')
            self.assertFalse((Path(tmp)/'unknown/bracket_00/right').exists())

    def test_rejected_birth_cannot_register_parent_witness(self):
        from update66_spin_batch_events import trial_engine
        original = SimpleNamespace(context=SimpleNamespace(_seeded_keys={(7, 1)}))
        isolated = trial_engine(original)
        isolated.context._seeded_keys.add((9, 885618))
        self.assertEqual(original.context._seeded_keys, {(7, 1)})

    def test_separate_contacts_are_not_merged(self):
        def area(a):
            return np.array([max(.2-a,0.), max(.39-a,0.), max(.391-a,0.)])
        segments = list(bracket_path(area,.5))
        self.assertEqual([s['changed'] for s in segments], [[0],[1],[2]])
        self.assertLess(segments[0]['right'],segments[1]['left'])
        self.assertLess(segments[1]['right'],segments[2]['left'])

    def test_overlapping_brackets_record_all_material_points(self):
        def area(a):
            return np.maximum(np.array([.125,.125,.75])-a,0.)
        segments = list(bracket_path(area,.5))
        self.assertEqual([s['changed'] for s in segments], [[0,1]])

    def test_open_then_close_remains_two_observed_events(self):
        def area(a):
            return np.array([max(.08-a,0.,a-.2)])
        segments = list(bracket_path(area,.5))
        self.assertEqual(len(segments),2)
        self.assertLess(segments[0]['right'],segments[1]['left'])

    def test_kkt_probe_is_a_directional_bound_in_the_scaled_coordinates(self):
        factor = SimpleNamespace(A=sparse.diags([4.,1.],format='csr'),
                                 free=np.array([0,1]),scale=np.array([.5,2.]))
        self.assertEqual(scaled_kkt_probe(factor,np.array([1.,0.]),[]),4.)
        self.assertEqual(scaled_kkt_probe(factor,np.array([0.,1.]),[]),1.)
