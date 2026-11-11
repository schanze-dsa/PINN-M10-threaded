"""Exact current supported areas and full AD sparse rows for selected keys.

Independent full-surface search determines the current overlap inventory.
Local stars retain all normal dependencies and actual positive contributions.
No force/pressure labels, mass clipping, fitted area law or physical acceptance.
"""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy import sparse
from query_projected_support import query_projected_support
from atomic_status import write_json_atomic

P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
R=DATA_ROOT
PAIRS={5:(4,5),7:(6,7),9:(8,9),11:(10,11)}


class SelectedAreaSupportEvent(ValueError):
    """A trial is outside the current supported-geometry domain, not a fit error."""


class CurrentSelectedArea:
    def __init__(self,contact_keys,selected_keys,output):
        self.keys=np.asarray(contact_keys,np.int64);selected=np.asarray(selected_keys,np.int64)
        lookup={tuple(key):i for i,key in enumerate(self.keys)}
        if selected.ndim!=2 or selected.shape[1]!=2 or len(np.unique(selected,axis=0))!=len(selected):raise ValueError('Unique selected material keys required')
        self.indices=np.array([lookup[tuple(key)] for key in selected]);self.selected=selected.copy();self.rows=3*len(self.keys)+self.indices
        self.output=Path(output);self.output.mkdir(exist_ok=False);self.calls=0
        nd=np.load(P/'model_inputs/nodes.npz');self.ids=nd['node_ids'];self.X0=nd['coordinates_mm'];self.dofs=np.full(len(self.ids),-1,np.int64)
        self.bodies=[];offset=0
        for body in range(1,5):
            mesh=np.load(R/('body_%d/mesh.npz'%body));ix=np.searchsorted(self.ids,mesh['node_ids'])
            np.testing.assert_array_equal(self.ids[ix],mesh['node_ids'])
            self.dofs[ix]=offset+3*np.arange(len(ix));self.bodies.append((ix,offset,mesh['X'].size));offset+=mesh['X'].size
        self.ndof=offset;self.pairs={}
        for cid in np.unique(selected[:,0]):
            sb,tb=PAIRS[int(cid)]
            sf=np.searchsorted(self.ids,np.load(P/('model_inputs/element_block_%02d.npy'%sb))[:,5:9])
            tf=np.searchsorted(self.ids,np.load(P/('model_inputs/element_block_%02d.npy'%tb))[:,5:9])
            sn,si=np.unique(sf,return_inverse=True);tn,ti=np.unique(tf,return_inverse=True)
            inventory=np.unique(sf);adj={int(v):[] for v in inventory}
            for i,face in enumerate(sf):
                for v in face:adj[int(v)].append(i)
            selection=np.flatnonzero(selected[:,0]==cid);query=np.searchsorted(self.ids[sn],selected[selection,1])
            np.testing.assert_array_equal(self.ids[sn][query],selected[selection,1])
            self.pairs[int(cid)]=dict(sf=sf,tf=tf,sn=sn,tn=tn,faces=si.reshape(sf.shape),targets=ti.reshape(tf.shape),adj=adj,selection=selection,query=query,
                pinball=float(np.load(P/('contact_sampling_20261029_v2/train/pair_%d_0.npz'%cid))['pinball']))
        write_json_atomic(self.output/'contract.json',dict(selected_material_keys=selected.tolist(),kinematic_rows=self.rows.tolist(),
            ndof=self.ndof,accepted_steps=0,FEM_field_labels=False,normal_dependencies='full incident source normals',
            body_model_refreshed=False,area_regularization=False,independent_relative_area_tolerance=1e-7))

    def local(self,X,g,query,pieces):
        from recorded_material_projection import RecordedMaterialProjection
        active=g['adj'][query];corners=np.unique(g['sf'][active])
        nf=np.array(sorted(set(i for node in corners for i in g['adj'][int(node)])))
        sn=np.unique(g['sf'][nf]);faces=np.searchsorted(sn,g['sf'][nf])
        tr=sorted(set(j for i in active for j in pieces[i]));tn=np.unique(g['tf'][tr]);targets=np.searchsorted(tn,g['tf'][tr]);ti={v:i for i,v in enumerate(tr)}
        pairs=[(int(np.searchsorted(nf,i)),ti[j]) for i in active for j in pieces[i]]
        if not pairs:raise SelectedAreaSupportEvent('Actual selected support disappeared; requires a physical event solve')
        xs=X[sn];xt=X[tn];q=int(np.searchsorted(sn,query))
        op=RecordedMaterialProjection(xs,faces,xt,targets,pairs,self.X0[sn],self.X0[tn],order=6,output_nodes=[q])
        return op,xs,xt,sn,tn,faces,targets,np.asarray(pairs)

    def __call__(self,displacement):
        import tensorflow as tf
        u=np.asarray(displacement,float)
        if u.shape!=(self.ndof,) or not np.isfinite(u).all():raise ValueError('Actual complete displacement required')
        X=self.X0.copy()
        for ix,offset,size in self.bodies:X[ix]+=u[offset:offset+size].reshape(-1,3)
        values=np.full(len(self.selected),np.nan);rr=[];cc=[];vv=[];reports=[];raw={};self.calls+=1
        for cid,g in self.pairs.items():
            search=query_projected_support(X[g['sn']],g['faces'],X[g['tn']],g['targets'],g['pinball'],g['query'])
            if search['failures'] or np.any(search['mass']<=0):
                write_json_atomic(self.output/('failure_%06d.json'%self.calls),dict(pair=cid,failures=search['failures'],mass=search['mass'].tolist(),accepted_steps=0))
                raise SelectedAreaSupportEvent('Actual selected support/geometry requires re-search and a physical event; no positive-area floor')
            pieces={i:[] for i in range(len(g['sf']))}
            for i,j,area in search['overlap_pieces']:
                if area>0:pieces[int(i)].append(int(j))
            for local_index,selected_index in enumerate(g['selection']):
                query=int(g['sn'][g['query'][local_index]])
                op,xs,xt,sn,tn,faces,targets,pairs=self.local(X,g,query,pieces)
                a=tf.constant(xs,tf.float64);b=tf.constant(xt,tf.float64)
                with tf.GradientTape() as tape:
                    tape.watch([a,b]);_,mass=op.values(a,b);scalar=tf.reduce_sum(mass)
                gradients=tape.gradient(scalar,[a,b],unconnected_gradients=tf.UnconnectedGradients.ZERO)
                M=np.concatenate([tf.convert_to_tensor(v).numpy().ravel() for v in gradients]);physical=float(search['mass'][local_index]);m=float(scalar)
                error=abs(m-physical)/physical
                if error>1e-7:raise ValueError('Exact local current area disagrees with independent complete search: '+str(error))
                columns=np.r_[(self.dofs[sn,None]+np.arange(3)).ravel(),(self.dofs[tn,None]+np.arange(3)).ravel()]
                if np.any(columns<0):raise ValueError('Local current-area node not in the response displacement inventory')
                values[selected_index]=m;rr.extend([int(selected_index)]*len(M));cc.extend(columns);vv.extend(M)
                prefix='row%d_'%selected_index
                raw.update({prefix+'xs':xs,prefix+'xt':xt,prefix+'source_node_ids':self.ids[sn],prefix+'target_node_ids':self.ids[tn],
                    prefix+'source_faces':faces,prefix+'target_faces':targets,prefix+'pairs':pairs,prefix+'columns':columns,prefix+'Jacobian':M})
                reports.append(dict(pair=cid,node=int(self.ids[query]),area_mm2=m,independent_area_mm2=physical,relative_area_difference=error))
        jac=sparse.coo_matrix((vv,(rr,cc)),shape=(len(self.selected),self.ndof)).tocsr()
        if not np.isfinite(values).all() or not np.isfinite(jac.data).all():raise ValueError('Incomplete actual selected area/Jacobian')
        file=self.output/('evaluation_%06d.npz'%self.calls)
        np.savez_compressed(file,area_mm2=values,selected_keys=self.selected,jacobian_indptr=jac.indptr,jacobian_indices=jac.indices,
            jacobian_data=jac.data,**raw)
        write_json_atomic(self.output/'status.json',dict(stage='current_selected_area_evaluated',evaluation=self.calls,rows=reports,
            raw_path=str(file),raw_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),accepted_steps=0))
        return values,jac
