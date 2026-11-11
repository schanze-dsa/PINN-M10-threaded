import unittest
import numpy as np
from scipy import sparse
from interface_body_operator import hex_stiffness,assemble_stiffness,rigid_modes,BodyResponse,remote_constraint

CORNERS=np.array([[-1.,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
class BodyOperatorTests(unittest.TestCase):
 def test_hex_energy_and_six_rigid_modes(self):
  X=CORNERS.copy();K=hex_stiffness(X[None],200000.,.3)[0];R=rigid_modes(X)
  np.testing.assert_allclose(K,K.T,atol=1e-10);np.testing.assert_allclose(K@R,0,atol=1e-9)
  self.assertEqual(np.count_nonzero(np.linalg.eigvalsh(K)>1e-6),18)
  A=np.array([[.001,.002,0],[0,-.0002,.0001],[0,0,.0003]]);u=(X@A.T).ravel();e=(A+A.T)/2;G=200000/2.6;lam=200000*.3/(1.3*.4)
  expected=8*(G*np.sum(e*e)+.5*lam*np.trace(e)**2)
  self.assertAlmostEqual(.5*u@K@u,expected,delta=1e-10)
 def test_sparse_assembly_and_fixed_response(self):
  X=CORNERS.copy();K=assemble_stiffness(X,np.arange(8)[None],200000.,.3);fixed=np.arange(12);ks=sparse.eye(24)*1e-4
  response=BodyResponse(K,ks,X,fixed=fixed);f=np.arange(24)*.01;u=response.solve(f)
  free=np.arange(12,24);expected=np.zeros(24);expected[free]=np.linalg.solve((K+ks).toarray()[np.ix_(free,free)],f[free])
  np.testing.assert_allclose(u,expected,rtol=1e-10,atol=1e-12)
 def test_floating_body_physical_springs_not_artificial_pins(self):
  X=CORNERS.copy();K=assemble_stiffness(X,np.arange(8)[None],200000.,.3);ks=sparse.eye(24)*.01
  response=BodyResponse(K,ks,X);R=rigid_modes(X);wanted=R@np.array([.001,-.002,.003,.0001,.0002,-.0003]);u=response.solve(ks@wanted)
  np.testing.assert_allclose(u,wanted,rtol=1e-8,atol=1e-10)
  self.assertLess(np.linalg.norm((K+ks)@u-ks@wanted),1e-8)
 def test_remote_five_constraints_and_reciprocity(self):
  X=CORNERS.copy();K=assemble_stiffness(X,np.arange(8)[None],200000.,.3);ks=sparse.eye(24)*.01
  C=remote_constraint(X,np.ones(8),[0,0,-5]);d=np.array([0,0,0,0,.0003]);response=BodyResponse(K,ks,X,C=C)
  u=response.solve(np.zeros(24),d);np.testing.assert_allclose(C@u,d,atol=1e-11)
  z=np.zeros(24);z[2::3]=1;np.testing.assert_allclose(C@z,0,atol=1e-14)
  rng=np.random.default_rng(1);a=rng.normal(size=24);b=rng.normal(size=24)
  self.assertAlmostEqual(a@response.solve(b),b@response.solve(a),delta=1e-8)
 def test_distorted_affine_patch(self):
  X=CORNERS.copy();X[6]+=[.2,.1,.3];K=hex_stiffness(X[None],200000.,.3)[0];R=rigid_modes(X)
  np.testing.assert_allclose(K@R,0,atol=1e-9);self.assertGreater(np.linalg.eigvalsh(K)[6],0)
 def test_retained_rigid_mode_reaction_and_adjoint(self):
  from interface_body_operator import RetainedBodyResponse
  X=CORNERS.copy();K=assemble_stiffness(X,np.arange(8)[None],200000.,.3);ks=sparse.eye(24)*1e-4
  response=RetainedBodyResponse(K,ks,X)
  self.assertEqual(response.retained_modes,6)
  rng=np.random.default_rng(9);f=rng.normal(size=24);alpha=rng.normal(size=6)*.001
  u,rho=response.solve(f,alpha=alpha)
  np.testing.assert_allclose(response.G@u,alpha,atol=1e-12)
  np.testing.assert_allclose((K+ks)@u+response.G.T@rho,f,atol=1e-8)
  gu=rng.normal(size=24);gr=rng.normal(size=6);df=rng.normal(size=24);da=rng.normal(size=6)*.001
  vf,va=response.adjoint(gu,gr);h=1e-5
  up,rp=response.solve(f+h*df,alpha=alpha+h*da);um,rm=response.solve(f-h*df,alpha=alpha-h*da)
  finite=(gu@(up-um)+gr@(rp-rm))/(2*h)
  self.assertAlmostEqual(finite,vf@df+va@da,delta=1e-7)

if __name__=='__main__':unittest.main()
