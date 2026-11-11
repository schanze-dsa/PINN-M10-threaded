import unittest,numpy as np
from complete_state_bundle import complete_increment_arrays


class CompleteStateBundleTests(unittest.TestCase):
    def data(self):
        c=dict(body1_u=np.zeros((2,3)),parameters=np.arange(4.),contact_keys=np.array([[5,1],[5,2]]),
            original_contact_keys=np.array([[5,1],[5,2],[5,3]]),original_supported_mask=np.array([True,True,False]),
            original_multipliers_N=np.array([[1.,.1,0],[2.,.2,0],[0.,0,0.]]))
        h={1:dict(F=np.eye(3)[None,None],strain=np.zeros((1,1,3,3)))}
        nn=dict(base_parameters=np.arange(4.),base_output=np.zeros((2,3)),base_reference_mass_mm2=np.ones(2),
            pressure_root=np.ones(2),tangent_base=np.zeros((2,2)),root_gain_sqrt_MPa=np.ones(2))
        return c,h,nn

    def test_entire_body_material_inventory_and_force_chart_are_saved(self):
        c,h,nn=self.data();elastic=np.array([[.1,0,0],[0,.1,0],[0,0,0.]])
        a=complete_increment_arrays(c,h,elastic,nn)
        np.testing.assert_array_equal(a['contact_keys'],c['original_contact_keys'])
        np.testing.assert_array_equal(a['contact_elastic_slip'],elastic)
        np.testing.assert_array_equal(a['nn_base_output'],nn['base_output'])
        np.testing.assert_array_equal(a['body1_F'],h[1]['F'])
        nn['base_output'][0]=9;self.assertEqual(a['nn_base_output'][0,0],0.)

    def test_missing_constitutive_memory_or_chart_is_rejected_not_filled(self):
        c,h,nn=self.data()
        with self.assertRaises(ValueError):complete_increment_arrays(c,{},np.zeros((3,3)),nn)
        del nn['pressure_root']
        with self.assertRaises(ValueError):complete_increment_arrays(c,h,np.zeros((3,3)),nn)

    def test_unsupported_elastic_memory_is_not_silently_reset(self):
        c,h,nn=self.data();elastic=np.zeros((3,3));elastic[2,0]=1.
        with self.assertRaises(ValueError):complete_increment_arrays(c,h,elastic,nn)
    def test_remote_pose_is_preserved_in_the_complete_transaction(self):
        c,h,nn=self.data();remote=dict(remote_rotation=np.eye(3),remote_pilot_position=np.array([.1,.2,.3]),
            remote_node_ids=np.array([10,20]),remote_weights=np.array([1.,2.]))
        a=complete_increment_arrays(c,h,np.zeros((3,3)),nn,remote_state=remote)
        np.testing.assert_array_equal(a['remote_pilot_position'],[.1,.2,.3])
        remote['remote_rotation'][0,0]=9.;self.assertEqual(a['remote_rotation'][0,0],1.)
    def test_partial_or_nonrotational_remote_state_is_rejected(self):
        c,h,nn=self.data()
        for remote in [dict(remote_rotation=np.eye(3)),dict(remote_rotation=np.zeros((3,3)),remote_pilot_position=np.zeros(3),remote_node_ids=np.array([10,20]),remote_weights=np.ones(2))]:
            with self.assertRaises(ValueError):complete_increment_arrays(c,h,np.zeros((3,3)),nn,remote_state=remote)

    def feature_data(self):
        from joint_multiscale_features import parameter_count
        c,h,nn=self.data();n=parameter_count(1,(2,),1,(1,2))
        c.update(parameters=np.zeros(n),network_feature_frequencies=np.array([1.,2.]),network_hidden_widths=np.array([2]),
            network_gauge_count=np.array(1),network_pair_ids=np.array([5]))
        nn.update(base_parameters=np.zeros(n),feature_frequencies=np.array([1.,2.]))
        return c,h,nn

    def test_explicit_multiscale_schema_survives_complete_state_checkpoint(self):
        c,h,nn=self.feature_data();a=complete_increment_arrays(c,h,np.zeros((3,3)),nn)
        for name in ['network_feature_frequencies','network_hidden_widths','network_gauge_count','network_pair_ids']:
            self.assertIn(name,a);np.testing.assert_array_equal(a[name],c[name])

    def test_changed_or_missing_feature_metadata_cannot_be_staged(self):
        c,h,nn=self.feature_data();nn['feature_frequencies']=np.array([1.,3.])
        with self.assertRaises(ValueError):complete_increment_arrays(c,h,np.zeros((3,3)),nn)
        c,h,nn=self.feature_data();del c['network_hidden_widths']
        with self.assertRaises(ValueError):complete_increment_arrays(c,h,np.zeros((3,3)),nn)


if __name__=='__main__':unittest.main()
