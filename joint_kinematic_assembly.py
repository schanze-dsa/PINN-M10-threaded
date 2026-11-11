"""Assemble matched current gap, material slip and mass (never stale rows).

H layout is [gap N, interleaved slip 2N, current mass N]. Body order is explicit.
Unsupported original inventory stays in metadata; it is not a resolved event.
"""
import numpy as np
from scipy import sparse


def assemble_joint_kinematics(pairs,body_dofs):
    if not pairs or not body_dofs:raise ValueError('Missing current interface/body inventory')
    offsets={};total=0
    for b,n in body_dofs.items():offsets[b]=total;total+=n
    N=sum(len(p['normal']['node_ids']) for p in pairs);rows=[];cols=[];values=[];hgap=[];hslip=[];hmass=[];keys=[];inventory=[];start=0
    seen=set()
    for p in pairs:
        cid=p['pair'];normal=p['normal'];material=p['material'];ids=np.asarray(normal['node_ids']);n=len(ids)
        if cid in seen or ids.ndim!=1 or len(np.unique(ids))!=n:raise ValueError('Duplicate pair/current node')
        seen.add(cid)
        if not np.array_equal(ids,material['node_ids']) or not np.array_equal(ids,p['physical_node_ids']):raise ValueError('Physical/gap/material node order mismatch')
        g=np.asarray(normal['gap']);m=np.asarray(normal['area']);s=np.asarray(material['slip'])
        if g.shape!=(n,) or m.shape!=(n,) or s.shape!=(n,2) or not all(np.isfinite(a).all() for a in [g,m,s]) or np.any(m<=0):raise ValueError('Invalid supported current kinematics')
        if not np.allclose(m,material['current_area'],rtol=1e-8,atol=0):raise ValueError('Normal/material current mass mismatch')
        original=np.asarray(material['original_inventory_ids']);mask=np.asarray(material['supported_mask'])
        if mask.dtype!=np.bool_ or mask.shape!=original.shape or not np.array_equal(original[mask],ids):raise ValueError('Lost original material inventory/support event')
        for kind,count,shift in [('normal_blocks',n,start),('slip_blocks',2*n,N+2*start),('area_blocks',n,3*N+start)]:
            if set(p[kind])!=set(p['bodies']):raise ValueError('Missing incident body derivative')
            for b,block in p[kind].items():
                a=sparse.coo_matrix(block)
                if a.shape!=(count,body_dofs[b]) or not np.isfinite(a.data).all():raise ValueError('Invalid current derivative block')
                rows.append(a.row+shift);cols.append(a.col+offsets[b]);values.append(a.data)
        hgap.append(g);hslip.append(s.ravel());hmass.append(m);keys.extend((cid,int(i)) for i in ids)
        inventory.append(dict(pair=cid,original_node_ids=original.tolist(),supported_node_ids=ids.tolist(),
            unsupported_node_ids=original[~mask].tolist(),newly_supported_node_ids=np.asarray(material.get('newly_supported_node_ids',[])).tolist(),events_resolved=False))
        start+=n
    H=sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(4*N,total)).tocsr()
    return H,np.r_[np.concatenate(hgap),np.concatenate(hslip),np.concatenate(hmass)],np.asarray(keys,np.int64),inventory
