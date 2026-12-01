"""Directional derivatives of the original actual-pressure friction return."""
import numpy as np


def actual_pressure_direction(force, h, prior, controls, dforce, dh):
    """Return tangential nodal-force and physical-work directions in N and N mm."""
    n = len(force)
    area = h[3*n:]
    e = prior+h[n:3*n].reshape(n,2)
    de = dh[n:3*n].reshape(n,2)
    mu = np.broadcast_to(controls['mu'],(n,))
    floor = np.broadcast_to(controls['kt_floor'],(n,))
    rate = mu/controls['slto']
    k_area_floor = area*floor
    k_area_pressure = rate*force[:,0]
    k_area = np.maximum(k_area_floor,k_area_pressure)
    dk_area = np.where(k_area_pressure>k_area_floor,rate*dforce[:,0],floor*dh[3*n:])
    trial = -k_area[:,None]*e
    dtrial = -dk_area[:,None]*e-k_area[:,None]*de
    norm = np.linalg.norm(trial,axis=1)
    limit = mu*force[:,0]
    slide = norm>limit
    tau = trial.copy()
    dtau = dtrial.copy()
    # The sticking branch also handles an exactly zero trial. Divide only
    # on the sliding branch, where the norm is strictly positive.
    unit = trial[slide]/norm[slide,None]
    tau[slide] = limit[slide,None]*unit
    perpendicular = dtrial[slide] - np.sum(unit*dtrial[slide],axis=1)[:,None]*unit
    dtau[slide] = (mu[slide]*dforce[slide,0])[:,None]*unit + (limit[slide]/norm[slide])[:,None]*perpendicular
    plastic = e+tau/k_area[:,None]
    dplastic = de+dtau/k_area[:,None]-tau*(dk_area/k_area**2)[:,None]
    dwork = -np.sum(dforce[:,1:]*plastic+force[:,1:]*dplastic,axis=1)
    return dtau,dwork
