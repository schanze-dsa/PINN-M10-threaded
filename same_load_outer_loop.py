"""Serial same-parent nonlinear refresh/NN continuation/replay controller.

Numerical subgate success never commits a load or certifies missing native,
history, MPC/EAS or accepted-network migration evidence. All rounds share one
remaining optimizer budget; refreshing a model does not reset neural weights.
"""
from pathlib import Path
import json,traceback
from atomic_status import write_json_atomic


def continue_same_load(context,seed,output,operations,*,remaining_updates,max_refreshes=8):
    if isinstance(remaining_updates,bool) or not isinstance(remaining_updates,int) or remaining_updates<1:
        raise ValueError('Original positive integer remaining optimizer budget required')
    if isinstance(max_refreshes,bool) or not isinstance(max_refreshes,int) or max_refreshes<1:raise ValueError('Finite outer refresh safety ceiling required')
    output=Path(output);output.mkdir(exist_ok=False);initial_budget=remaining_updates;current=dict(seed);built=set();completed=[]
    def state(stage,**extra):
        context.verify_parent_unchanged()
        result=dict(stage=stage,parent_id=context.parent_id,target_angle_deg=context.target_angle_deg,
            remaining_updates=remaining_updates,actual_optimizer_updates=initial_budget-remaining_updates,
            physical_accepted=False,load_advancement_enabled=False,full15deg_ready=False,**extra)
        write_json_atomic(output/'status.json',result);return result
    def done(stage,**extra):
        value=state(stage,retained_seed=current,rounds=completed,**extra);write_json_atomic(output/'summary.json',value);return value
    try:
        for number in range(max_refreshes):
            before=operations.describe(context,current)
            if before['contact_numeric_passed']:return done('numeric_contact_target_requires_full_certification')
            if remaining_updates==0:return done('original_optimizer_budget_exhausted')
            folder=output/('outer_%03d'%number);folder.mkdir();state('same_load_rebalance',outer=number)
            balanced=operations.rebalance(context,current,folder/'rebalance')
            if balanced.get('nonlinear_equilibrium_verified') is not True:raise ValueError('Independent rebalance failed; no operator or training')
            balanced=dict(current,**balanced);start=operations.describe(context,balanced)
            if start['field_sha256'] in built:raise ValueError('Refuse duplicate operator assembly on the same unchanged field')
            built.add(start['field_sha256']);state('building_current_configuration_operator',outer=number)
            operator=operations.build(context,balanced,folder/'operator')
            state('continuing_current_network',outer=number)
            learned=operations.train(context,operator,balanced,folder/'train',remaining_updates)
            count=learned.get('actual_optimizer_updates')
            if isinstance(count,bool) or not isinstance(count,int) or not 0<=count<=remaining_updates:raise ValueError('Actual shared optimizer budget exceeded')
            remaining_updates-=count
            state('independent_full_physical_replay',outer=number)
            audit=operations.replay(context,learned,folder/'final_replay');proposed=dict(learned,audit_path=str(audit))
            after=operations.describe(context,proposed)
            row=dict(outer=number,before=start,after=after,actual_optimizer_updates=count,remaining_updates=remaining_updates,
                proposed_seed=proposed,operator_path=str(operator),physical_accepted=False)
            completed.append(row);write_json_atomic(folder/'decision.json',row)
            if learned.get('solver_failed'):return done('solver_failure_saved_and_independently_replayed',latest_rejected_proposal=proposed)
            if count==0:return done('no_optimizer_progress_requires_repair',latest_rejected_proposal=proposed)
            if not after['score']<start['score']:return done('no_independent_contact_improvement',latest_rejected_proposal=proposed)
            current=proposed
            if after['contact_numeric_passed']:return done('numeric_contact_target_requires_full_certification')
            if remaining_updates==0:return done('original_optimizer_budget_exhausted')
            # Continued radius/stationarity failures may need a new same-load
            # model; independent replay/support checks above remain mandatory.
        return done('outer_refresh_safety_ceiling_no_load_acceptance')
    except Exception:
        write_json_atomic(output/'failure.json',dict(error=traceback.format_exc(),parent_id=context.parent_id,
            target_angle_deg=context.target_angle_deg,remaining_updates=remaining_updates,retained_seed=current,
            physical_accepted=False,load_advancement_enabled=False));raise
