"""Bind a preserved NN force chart to the actual next increment's old memory.

Chart pressure roots, masses, NN basis and normalization are force coordinates;
normal_multiplier_history_MPa is instead the previous solve's constitutive
input. After accepting a step it must read the newly accepted normal memory.
This is not an inferred augmentation update or native-history certification.
"""
import hashlib
import numpy as np
from increment_configuration import increment_metadata


def bind_accepted_chart_history(chart,keys,context):
    context.verify_parent_unchanged();old=context.store.recover()['arrays']
    keys=np.asarray(keys)
    if not np.array_equal(keys,old.get('nn_supported_keys')) or not np.array_equal(keys,old['contact_keys'][old['contact_supported']]):
        raise ValueError('Changed neural material support requires explicit chart/event handling')
    saved={name[3:]:value for name,value in old.items() if name.startswith('nn_') and name!='nn_supported_keys'}
    if set(chart)!=set(saved) or any(not np.array_equal(chart[name],value) for name,value in saved.items()):
        raise ValueError('Force chart must be the exact complete accepted neural chart')
    required={'base_parameters','base_output','base_reference_mass_mm2','pressure_root','tangent_base','root_gain_sqrt_MPa','normal_mode_code','normal_multiplier_history_MPa'}
    mode=np.asarray(chart.get('normal_mode_code'))
    if not required.issubset(chart) or mode.shape!=() or mode.dtype.kind not in 'iu' or mode.item()!=1:
        raise ValueError('Explicit original augmented-normal chart and input memory required')
    n=len(keys);previous=np.asarray(chart['normal_multiplier_history_MPa'],float)
    if previous.shape!=(n,) or not np.isfinite(previous).all() or np.any(previous<0):raise ValueError('Invalid saved normal constitutive input')
    current=np.asarray(context.normal_history(keys),float)
    if current.shape!=(n,) or not np.isfinite(current).all() or np.any(current<0):raise ValueError('Invalid actual accepted normal memory')
    result={name:np.array(value,copy=True) for name,value in chart.items()}
    result['normal_multiplier_history_MPa']=current.copy()
    unchanged={name:hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest() for name,value in chart.items() if name!='normal_multiplier_history_MPa'}
    context.verify_parent_unchanged()
    report=dict(stage='next_chart_constitutive_input_bound_to_accepted_state',**increment_metadata(context),
        previous_constitutive_input_MPa=previous.tolist(),actual_accepted_input_MPa=current.tolist(),
        normal_input_changed=not np.array_equal(previous,current),unchanged_force_chart_tensor_sha256=unchanged,
        force_chart_coordinates_changed=False,accepted_state_changed=False,native_history_certified=False,FEM_field_labels=False)
    return result,report
