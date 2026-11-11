"""Normal-branch GN proposals with the original full-objective descent filter.

This is a diagnostic optimization pilot in NN parameter space, not a hard
normal layer or complete active-set contact solver. No force fields are clipped.
"""
import numpy as np
from joint_gauss_newton import constrained_gauss_newton
from joint_interface_problem import InfeasibleJointTrial


class NormalRows:
    def __init__(self,full,count):
        self.full=full;self.count=count
        if isinstance(count,bool) or not isinstance(count,int) or not 0<count<=len(full.r):raise ValueError('Actual normal-row count required')
        self.r=np.asarray(full.r[:count],float).copy()
    def jvp(self,direction):return self.full.jvp(direction)[:self.count]
    def vjp(self,cotangent):
        w=np.asarray(cotangent,float)
        if w.shape!=(self.count,):raise ValueError('Complete normal cotangent required')
        padded=np.zeros_like(self.full.r);padded[:self.count]=w
        return self.full.vjp(padded)
    @property
    def jvp_calls(self):return getattr(self.full,'jvp_calls',0)
    @property
    def vjp_calls(self):return getattr(self.full,'vjp_calls',0)


def normal_leading_gauss_newton(evaluate,linearize,constraints,x0,*,normal_evaluate,normal_count,**options):
    original_update=options.pop('on_update',None);original_trial=options.pop('on_trial',None)
    original_guard=options.pop('trial_guard',None);original_linear=options.pop('on_linear',None)
    full_ceiling=[float(evaluate(x0)['loss'])]
    def guard(x,normal_value):
        full=evaluate(x)
        if original_guard is not None:original_guard(x,full)
        if full['loss']>full_ceiling[0]:raise InfeasibleJointTrial('normal_pilot_requires_original_full_loss_descent',full['raw'])
        return full
    def update(k,x,normal_value):
        full=evaluate(x);full_ceiling[0]=float(full['loss'])
        if original_update is not None:original_update(k,x,full)
    def trial(x,normal_value,error):
        if original_trial is not None:original_trial(x,None if normal_value is None else evaluate(x),error)
    def linear(row):
        if original_linear is not None:original_linear(dict(**row,direction_residual_scope='normal active-branch rows',original_full_loss_monotone_filter=True))
    result=constrained_gauss_newton(normal_evaluate,lambda x:NormalRows(linearize(x),normal_count),constraints,x0,
        on_update=update,on_trial=trial,trial_guard=guard,on_linear=linear,**options)
    result['evaluation']=evaluate(result['parameters'])
    result['direction_objective']='normal active-branch residual; original full loss protected'
    return result
