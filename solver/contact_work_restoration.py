"""Use the failed signed-work condition as a feasibility restoration target."""
import numpy as np


def physical_objective(physical,jacobian,points):
    r = physical['physical_residual']
    normal = slice(0,points)
    friction = slice(points,3*points)
    contact = slice(0,3*points)
    work = slice(3*points,4*points)
    if physical['negative_dissipation']>0:
        scale = physical['negative_work_norm']
        return r[work]/scale,jacobian[work]/scale,np.array([r[contact]@jacobian[contact]]),'negative_work_restoration'
    slopes = np.array([r[normal]@jacobian[normal],r[friction]@jacobian[friction]])
    return r,jacobian,slopes,'contact_residual_descent'


def trial_objective(base,trial,mode):
    if not trial['cone_pass']:
        return float('inf'),False
    if mode=='negative_work_restoration':
        merit = (trial['negative_work_norm']/base['negative_work_norm'])**2
        contact_ok = (trial['normal_merit']+trial['friction_merit']
            <=base['normal_merit']+base['friction_merit']+1e-13)
    else:
        merit = trial['combined_merit']
        contact_ok = (trial['normal_merit']<=base['normal_merit']+1e-13
            and trial['friction_merit']<=base['friction_merit']+1e-13)
    work_ok = (trial['negative_dissipation']<=base['negative_dissipation']
        and trial['negative_work_norm']<=base['negative_work_norm']+1e-13)
    return float(merit),bool(contact_ok and work_ok)
