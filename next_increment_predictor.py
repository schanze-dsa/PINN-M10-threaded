"""Next-angle kinematic guess from the actual accepted complete checkpoint.

Preserves all accepted material/NN/contact history. A rigid remote predictor is
an initial guess requiring fresh contact search and nonlinear equilibration;
it is never an accepted response or proof of a solved load increment.
"""
from pathlib import Path
import hashlib
import numpy as np
from atomic_status import write_json_atomic
from increment_configuration import increment_metadata
from increment_remote_configuration import RemoteConstraintConfiguration
from finite_kinematics import rotation_z
from accepted_force_chart_history import bind_accepted_chart_history
from increment_network_schema import accepted_network_schema


def predict_from_accepted(context,meshes,boundary,output,*,remote_body=3):
    if sorted(meshes)!=sorted(context.body_ids) or remote_body not in meshes:raise ValueError('Exact accepted body mesh inventory required')
    context.verify_parent_unchanged();old=context.store.recover();a=old['arrays'];keys=a['contact_keys'];supported=a['contact_supported']
    if not np.array_equal(a.get('nn_supported_keys'),keys[supported]):raise ValueError('Complete accepted force-chart material identity required')
    required=['base_parameters','base_output','base_reference_mass_mm2','pressure_root','tangent_base','root_gain_sqrt_MPa']
    if any('nn_'+k not in a for k in required):raise ValueError('Actual complete accepted neural force chart required')
    data=dict(parameters=a['network_parameters'].copy(),contact_keys=keys[supported].copy(),multipliers_N=a['contact_multipliers_N'][supported].copy(),
        original_contact_keys=keys.copy(),original_supported_mask=supported.copy(),original_multipliers_N=a['contact_multipliers_N'].copy(),
        accepted_steps=np.array(context.accepted_steps))
    data.update(accepted_network_schema(a))
    for b,m in meshes.items():
        u=context.old_body_displacement(b)
        if u.shape!=np.shape(m['X']):raise ValueError('Accepted body displacement/reference topology differs')
        data['body%d_u'%b]=u.copy()
    remote=RemoteConstraintConfiguration(context,boundary,meshes[remote_body],body=remote_body)
    mesh=meshes[remote_body];X=np.asarray(mesh['X']);current=X+data['body%d_u'%remote_body]
    delta=rotation_z(np.deg2rad(context.target_angle_deg))@remote.pose['rotation'].T
    old_pilot=remote.pose['pilot_position'];pilot=old_pilot.copy();pilot[:2]=np.asarray(boundary['pilot_point'])[:2]
    predicted=(current-old_pilot)@delta.T+pilot
    u=predicted-X;fixed=np.asarray(mesh['fixed_dofs'])
    if np.any(abs(u.ravel()[fixed]-data['body%d_u'%remote_body].ravel()[fixed])>1.e-14):raise ValueError('Rigid remote initial guess conflicts with original fixed body DOFs')
    data['body%d_u'%remote_body]=u
    ix=np.searchsorted(mesh['node_ids'],remote.node_ids);error=remote.residual(predicted[ix])
    if not np.isfinite(error).all() or np.max(abs(error))>1.e-10:raise ValueError('Next-angle remote predictor failed its actual five constraints')
    output=Path(output);output.mkdir(exist_ok=False);file=output/'candidate.npz';np.savez_compressed(file,**data)
    chart={k[3:]:v.copy() for k,v in a.items() if k.startswith('nn_') and k!='nn_supported_keys'}
    chart,chart_history=bind_accepted_chart_history(chart,keys[supported],context)
    np.savez_compressed(output/'accepted_force_chart.npz',**chart)
    write_json_atomic(output/'force_chart_history.json',chart_history)
    np.savez_compressed(output/'raw_predictor.npz',old_remote_pilot=old_pilot,new_remote_pilot=pilot,delta_rotation=delta,remote_constraint_error=error)
    context.verify_parent_unchanged()
    result=dict(stage='next_increment_kinematic_guess_saved',**increment_metadata(context),candidate_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        remote_constraint_linf=float(np.max(abs(error))),physical_accepted=False,nonlinear_equilibrium_verified=False,
        accepted_contact_forces_changed=False,old_material_history_reset=False,FEM_field_labels=False)
    write_json_atomic(output/'summary.json',result);return result
