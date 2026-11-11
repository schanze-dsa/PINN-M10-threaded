"""Line-search admissibility, not a new physical loss or acceptance rule.

Keeps the full original objective/gradient. A lower scalar objective may not
spend the starting normal or friction residual budget. This can stop a search;
it does not certify convergence or resolve incompatible descent directions.
"""
import numpy as np
from joint_interface_problem import InfeasibleJointTrial


class ContactComponentFilter:
    def __init__(self,evaluate,initial):
        self.evaluate=evaluate
        start=evaluate(np.asarray(initial,float))
        self.ceilings={name:float(start['terms'][name]) for name in ['normal','friction']}
        if any(not np.isfinite(v) or v<0 for v in self.ceilings.values()):
            raise ValueError('Invalid initial contact residual energy')

    def __call__(self,parameters):
        value=self.evaluate(parameters)
        return self.validate(value)

    def validate(self,value):
        for name,ceiling in self.ceilings.items():
            energy=float(value['terms'][name])
            if not np.isfinite(energy) or energy<0:raise ValueError('Invalid contact residual energy '+name)
            if energy>ceiling:
                raise InfeasibleJointTrial('contact_component_ceiling:'+name,value['raw'])
        return value
