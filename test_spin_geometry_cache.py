import unittest
from unittest.mock import Mock
import numpy as np
from spin_geometry_cache import GeometryCache


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.calc = Mock(side_effect=lambda *args: {'mass': np.ones(2)})
        self.cache = GeometryCache(self.calc)
        self.x = np.ones((5, 3))
        self.faces = np.arange(4).reshape(1, 4)
        self.pair = (9, 1, 2, self.faces, self.faces.copy(), .3)

    def run_scan(self):
        return self.cache(None, self.pair, self.x)

    def test_revisit_and_unrelated_node(self):
        self.run_scan()['mass'] = None
        self.x[4] += 1
        self.assertEqual(len(self.run_scan()['mass']), 2)
        self.assertEqual(self.calc.call_count, 1)
        self.assertFalse(self.run_scan()['mass'].flags.writeable)

    def test_face_topology_pinball_and_one_ulp(self):
        self.run_scan()
        self.x[0,0] = np.nextafter(1., 2.)
        self.run_scan()
        self.faces[0] = self.faces[0,::-1]
        self.run_scan()
        self.pair = (*self.pair[:5], .4)
        self.run_scan()
        self.assertEqual(self.calc.call_count, 4)

    def test_bounded_storage(self):
        self.cache = GeometryCache(self.calc, max_bytes=1)
        self.run_scan()
        self.run_scan()
        self.assertEqual(self.calc.call_count, 2)
