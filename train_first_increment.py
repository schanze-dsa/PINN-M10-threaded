"""Four-body, no FEM-field-label FIRST INCREMENT diagnostic training.

Deliberate safety boundary: no history commit, no automatic load advancement,
no claim of native ANSYS contact/MPC equivalence or converged M10 solution.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import argparse,json,time,traceback,hashlib,zipfile
import numpy as np
import tensorflow as tf
from training_core import Field,Pressure,hex_map,zero_history_friction
from finite_bulk import mixed_bulk_residual,first_piola,inverse3,determinant3
from boundary_batch import evaluate_boundary
from coupled_contact import normal_projection_residual

P=Path(__file__).resolve().parent

def quad_sample(vertices,faces,areas,n,rng):
    ix=rng.choice(len(faces),n,p=areas/areas.sum());T=vertices[faces[ix]]
    xi=rng.uniform(-1,1,(n,2));sign=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    N=.25*(1+xi[:,0,None]*sign[:,0])*(1+xi[:,1,None]*sign[:,1])
    dx=.25*sign[:,0]*(1+xi[:,1,None]*sign[:,1]);dy=.25*sign[:,1]*(1+xi[:,0,None]*sign[:,0])
    cross=np.cross(np.einsum('ni,nij->nj',dx,T),np.einsum('ni,nij->nj',dy,T));j=np.linalg.norm(cross,axis=1)
    if np.any(j<=0):raise ValueError('Invalid sampled surface Jacobian')
    return dict(X=np.einsum('ni,nij->nj',N,T),N=cross/j[:,None],w=4*j/areas[ix])

class Sampler:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed)
        self.body=[dict(np.load(P/'training_inputs'/('body_%d.npz'%b))) for b in range(1,5)]
        self.free=[dict(np.load(P/'training_inputs'/('free_%d.npz'%b))) for b in range(1,5)]
        files=sorted((P/'training_inputs').glob('pair_*.npz'),key=lambda f:tuple(map(int,f.stem.split('_')[1:])))
        self.pair=[dict(np.load(f)) for f in files]
    def batch(self,nb,ns,nc):
        bodies=[];contacts=[]
        for d,f in zip(self.body,self.free):
            ix=self.rng.choice(len(d['volume']),nb,p=d['volume']/d['volume'].sum())
            T=d['vertices'][d['connectivity'][ix]]
            x,j=hex_map(T,self.rng.uniform(-1,1,(nb,3)))
            bodies.append(dict(X=x,w=8*j/d['volume'][ix],
                free=quad_sample(f['vertices'],f['faces'],f['area'],ns,self.rng),
                boundary=quad_sample(d['vertices'],d['surface'],d['surface_area'],ns,self.rng)))
        for d in self.pair:
            ix=getattr(self,'contact_rng',self.rng).integers(0,len(d['slave']),nc)
            sample={k:d[k][ix] for k in ('slave','target','normal','slave_normal','eligible')}
            sample['weight']=d.get('sampling_weight',np.ones(len(d['slave'])))[ix]
            contacts.append(sample)
        return tf.nest.map_structure(lambda x:tf.convert_to_tensor(x,tf.bool if np.asarray(x).dtype==bool else tf.float64),dict(bodies=bodies,contacts=contacts))

def state_file(path,state):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state,indent=2),encoding='utf-8');temporary.replace(path)

class Problem:
    def __init__(self,args,sampler):
        self.args=args;self.sampler=sampler
        self.fields={i+1:Field(d['bounds_min'],d['bounds_max'],args.width,3) for i,d in enumerate(sampler.body)}
        self.pressures=[]
        for cid in [5,7,9,11]:
            d=dict(np.load(P/'training_inputs'/('pair_%d_0.npz'%cid)))
            self.pressures.append(Pressure(np.minimum(d['slave'].min(0),d['target'].min(0)),np.maximum(d['slave'].max(0),d['target'].max(0)),args.width))
        self.boundary=dict(np.load(P/'model_inputs/boundary_inputs.npz'))
        for b,f in self.fields.items():f(tf.constant(sampler.body[b-1]['bounds_min'][None],tf.float64))
        for i,p in enumerate(self.pressures):p(tf.constant(sampler.pair[i*2]['slave'][:1],tf.float64))
        self.variables=[v for f in list(self.fields.values())+self.pressures for v in f.trainable_variables]
        self.theta=args.angle_deg*np.pi/180.;self.uscale=max(7.85*self.theta,1e-5)
        self.optimizer=tf.keras.optimizers.Adam(args.lr)

    def point(self,body,X,N=None):
        field=self.fields[body]
        with tf.GradientTape() as tape:
            tape.watch(X);u,s=field(X)
        F=tape.batch_jacobian(u,X)+tf.eye(3,dtype=tf.float64)
        J=determinant3(F);tf.debugging.assert_positive(J)
        out=dict(u=u,s=s,F=F,P=first_piola(F,s))
        if N is not None:
            cof=J[:,None]*tf.einsum('nij,nj->ni',tf.linalg.matrix_transpose(inverse3(F)),N)
            out['normal']=cof/tf.linalg.norm(cof,axis=1)[:,None]
            out['traction_reference']=tf.einsum('nij,nj->ni',s,cof)
        return out

    def evaluate(self,batch):
        losses={};raw=[];volP=[]
        for b,d in enumerate(batch['bodies'],1):
            n=tf.shape(d['X'])[0];eye=tf.eye(3,batch_shape=[n],dtype=tf.float64)
            bulk=mixed_bulk_residual(self.fields[b],d['X'],eye,tf.zeros_like(eye),200000.,.3)
            losses['body%d_equilibrium'%b]=tf.reduce_mean(d['w'][:,None]*(bulk['equilibrium']/10.)**2)
            losses['body%d_constitutive'%b]=tf.reduce_mean(d['w'][:,None,None]*(bulk['constitutive']/100.)**2)
            volP.append(tf.reduce_mean(d['w'][:,None,None]*bulk['piola'],axis=0))
            fr=d['free'];a=self.point(b,fr['X'],fr['N'])
            losses['body%d_free'%b]=tf.reduce_mean(fr['w'][:,None]*(tf.einsum('nij,nj->ni',a['s'],a['normal'])/100.)**2)
        for k,d in enumerate(batch['contacts']):
            info=self.sampler.pair[k];ba=int(info['slave_body']);bb=int(info['target_body'])
            weight=d.get('weight',tf.ones(tf.shape(d['slave'])[:1],tf.float64))
            if k%2==1:
                # Native pairs are asymmetric. Reverse pools only check FREE
                # parts of the broad target outside pinball; never invent a
                # second unilateral contact law from reverse signed distances.
                a=self.point(ba,d['slave'],d['slave_normal'])
                free=tf.cast(tf.logical_not(d['eligible']),tf.float64)
                tr=tf.einsum('nij,nj->ni',a['s'],a['normal'])
                losses['pair%d_target_extension_free'%k]=tf.reduce_mean(weight[:,None]*free[:,None]*(tr/100.)**2)
                continue
            a=self.point(ba,d['slave'],d['slave_normal']);b=self.point(bb,d['target'],d['normal'])
            n=b['normal'];rel=d['slave']+a['u']-d['target']-b['u']
            gap=tf.reduce_sum(rel*n,axis=1)
            # Initial relative separation is transported by current target F's
            # polar rotation. History is zero in this diagnostic first step.
            from finite_bulk import polar_rotation
            rotated=tf.einsum('nij,nj->ni',polar_rotation(b['F']),d['slave']-d['target'])
            delta=rel-rotated;ds=delta-tf.reduce_sum(delta*n,axis=1)[:,None]*n
            pressure=self.pressures[k//2](d['slave'])
            eligible=tf.cast(d['eligible'],tf.float64)
            tau=zero_history_friction(ds,pressure,.15,float(info['slto']))*eligible[:,None]
            traction=eligible[:,None]*pressure[:,None]*n+tau
            rs=tf.einsum('nij,nj->ni',a['s'],a['normal'])-traction
            rt=(tf.einsum('nij,nj->ni',b['s'],n)+traction)*eligible[:,None]
            normal=normal_projection_residual(gap,pressure,100000.)
            normal=eligible*normal+(1-eligible)*pressure
            losses['pair%d_traction'%k]=tf.reduce_mean(weight[:,None]*((rs/100.)**2+(rt/100.)**2))
            losses['pair%d_normal'%k]=tf.reduce_mean(weight*(normal/100.)**2)
            losses['pair%d_penetration'%k]=tf.reduce_mean(weight*(eligible*tf.nn.relu(-gap)/.001)**2)
            raw.append(dict(pressure=pressure,traction=tau,gap=gap,eligible=d['eligible'],slave=d['slave'],target=d['target']))
        bc=evaluate_boundary(self.fields,self.boundary,np.zeros_like(self.boundary['remote_points']),self.boundary['pilot_point'],self.theta)
        q=bc['remote_pilot_increment'];r=bc['remote_prescribed']
        losses['fixed']=tf.reduce_mean((bc['fixed_displacement']/self.uscale)**2)
        losses['remote']=tf.reduce_mean((r/tf.constant([self.uscale,self.uscale,self.theta,self.theta,self.theta],tf.float64))**2)
        # Constant and affine weak tests include actual spring point forces.
        # Finite test set only, not full local weak convergence certification.
        for b,d in enumerate(batch['bodies'],1):
            surf=d['boundary'];a=self.point(b,surf['X'],surf['N']);area=float(self.sampler.body[b-1]['surface_area'].sum())
            volume=float(self.sampler.body[b-1]['volume'].sum())
            tr=a['traction_reference'];force=area*tf.reduce_mean(surf['w'][:,None]*tr,axis=0)
            moment=area*tf.reduce_mean(surf['w'][:,None,None]*tf.einsum('ni,nj->nij',tr,surf['X']),axis=0)-volume*volP[b-1]
            for spring in bc['weak_spring_forces']:
                if spring['body']==b:
                    ff=spring['force'];XX=tf.constant(self.boundary['spring_points'][spring['indices']],tf.float64)
                    force+=tf.reduce_sum(ff,axis=0);moment+=tf.einsum('ni,nj->ij',ff,XX)
            losses['body%d_weak_force'%b]=tf.reduce_mean((force/(100*area))**2)
            losses['body%d_weak_linear'%b]=tf.reduce_mean((moment/(100*area*20.))**2)
        total=tf.add_n(list(losses.values()))
        return total,losses,raw,q,bc['weak_spring_energy']

    @tf.function(reduce_retracing=True)
    def train(self,batch):
        with tf.GradientTape() as tape:loss,terms,_,_,_=self.evaluate(batch)
        gradients=tape.gradient(loss,self.variables)
        if any(g is None for g in gradients):raise ValueError('Disconnected trainable parameter')
        for g in gradients:tf.debugging.assert_all_finite(g,'Nonfinite training gradient')
        gradients,norm=tf.clip_by_global_norm(gradients,100.)
        self.optimizer.apply_gradients(zip(gradients,self.variables))
        return loss,terms,norm

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True);parser.add_argument('--iterations',type=int,default=3000)
    parser.add_argument('--bulk',type=int,default=24);parser.add_argument('--surface',type=int,default=32)
    parser.add_argument('--contact',type=int,default=48);parser.add_argument('--width',type=int,default=24)
    parser.add_argument('--lr',type=float,default=.0003);parser.add_argument('--angle-deg',type=float,default=.03)
    parser.add_argument('--gpu-mb',type=int,default=6144);parser.add_argument('--seed',type=int,default=20261028)
    args=parser.parse_args();O=Path(args.output).resolve();O.mkdir(parents=True,exist_ok=True)
    tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    devices=tf.config.list_physical_devices('GPU')
    if devices:tf.config.set_logical_device_configuration(devices[0],[tf.config.LogicalDeviceConfiguration(memory_limit=args.gpu_mb)])
    tf.keras.utils.set_random_seed(args.seed)
    state=dict(status='initializing',pid=os.getpid(),iteration=0,budget=args.iterations,
        angle_deg=args.angle_deg,FEM_field_labels_used=False,acceptance_enabled=False,
        accepted_steps=0,load_advancement_enabled=False,scope='diagnostic first increment',
        gpu_available=bool(devices),configuration=vars(args),started_unix=time.time())
    state_file(O/'status.json',state)
    limitations=['initial triangle pairing frozen; no geometry outer search update',
        'incremental linearized deformable remote, not finite total-angle native MPC',
        'KT=mu*p/SLTO baseline; native internal stiffness range corrections unreplicated',
        'constant/affine spring weak tests only; no local weak convergence proof',
        'finite collocation pools; not sampling/seed converged',
        'no history commit or load advancement; not a formally accepted M10 solution']
    state_file(O/'limitations.json',dict(limitations=limitations))
    with zipfile.ZipFile(O/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in P.glob('*.py'):z.write(f,f.name)
    state_file(O/'input_hashes.json',{str(f.relative_to(P)):hashlib.sha256(f.read_bytes()).hexdigest() for folder in ['model_inputs','training_inputs'] for f in (P/folder).glob('*') if f.is_file()})
    sampler=Sampler(args.seed);audit_sampler=Sampler(args.seed+104729);problem=Problem(args,sampler)
    state['trainable_device']=problem.variables[0].device
    state['trainable_parameters']=int(sum(np.prod(v.shape) for v in problem.variables))
    state_file(O/'status.json',state)
    print(json.dumps({k:state[k] for k in ['pid','trainable_device','trainable_parameters','scope']}),flush=True)
    ckpt=tf.train.Checkpoint(optimizer=problem.optimizer,**{'body%d'%i:f for i,f in problem.fields.items()},**{'pressure%d'%i:f for i,f in enumerate(problem.pressures)})
    manager=tf.train.CheckpointManager(ckpt,str(O/'checkpoints'),max_to_keep=3)
    audit=audit_sampler.batch(max(args.bulk,32),max(args.surface,48),max(args.contact,64))
    np.savez_compressed(O/'fixed_audit_leaves.npz',**{'leaf%03d'%i:v.numpy() for i,v in enumerate(tf.nest.flatten(audit))})
    started=time.time();best=np.inf;stale=0
    try:
        state['status']='tracing_and_training';state_file(O/'status.json',state)
        with (O/'loss.jsonl').open('a',encoding='utf-8',buffering=1) as log:
            for i in range(1,args.iterations+1):
                batch=sampler.batch(args.bulk,args.surface,args.contact)
                loss,terms,norm=problem.train(batch)
                value=float(loss);row=dict(iteration=i,loss=value,gradient_norm=float(norm),elapsed_seconds=time.time()-started,terms={k:float(v) for k,v in terms.items()})
                if not np.isfinite(value):raise FloatingPointError('Nonfinite objective')
                state.update(iteration=i,last_loss=value,elapsed_seconds=row['elapsed_seconds'])
                if i==1 or i%10==0:
                    log.write(json.dumps(row)+'\n');print(json.dumps({k:row[k] for k in ['iteration','loss','gradient_norm','elapsed_seconds']}),flush=True)
                    state.update(status='training',iteration=i,last_loss=value,elapsed_seconds=row['elapsed_seconds'],updated_unix=time.time())
                    state_file(O/'status.json',state)
                if i==1 or i%100==0 or i==args.iterations:
                    av,at,raw,pilot,energy=problem.evaluate(audit)
                    arow=dict(iteration=i,loss=float(av),terms={k:float(v) for k,v in at.items()},pilot_increment=pilot.numpy().tolist(),spring_energy_Nmm=float(energy),accepted=False)
                    state_file(O/'audit_latest.json',arow)
                    arrays={}
                    for k,r in enumerate(raw):
                        for name,v in r.items():arrays['pair%d_%s'%(k,name)]=v.numpy()
                    for b,d in enumerate(audit['bodies'],1):
                        u,s=problem.fields[b](d['X']);arrays['body%d_X'%b]=d['X'].numpy();arrays['body%d_u'%b]=u.numpy();arrays['body%d_stress'%b]=s.numpy()
                    np.savez_compressed(O/('raw_%06d.npz'%i),**arrays)
                    manager.save(checkpoint_number=i)
                    state['last_checkpoint_iteration']=i;state['independent_loss']=float(av);state_file(O/'status.json',state)
                    if float(av)<best*(1-1e-4):best=float(av);stale=0
                    else:stale+=1
                    if stale>=6:
                        state['status']='stopped_independent_plateau';break
        if state['status']=='training':state['status']='budget_finished_unaccepted'
    except Exception:
        state['status']='failed';state['error']=traceback.format_exc();(O/'failure.txt').write_text(state['error'],encoding='utf-8')
        raise
    finally:
        state['finished_unix']=time.time();state_file(O/'status.json',state)

if __name__=='__main__':main()

