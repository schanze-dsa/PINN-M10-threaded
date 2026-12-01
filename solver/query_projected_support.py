"""Reintegrate all incident faces of explicit query nodes on the full surface.

This diagnostic query preserves full-surface normals, original target search,
quadrature and every positive support. It does not resolve a loading event or
change the existing full-geometry kernel/cache provenance.
"""
import numpy as np
from scipy.spatial import cKDTree
from projected_overlap import integrate_quad_overlap
from surface_projection_geometry import nodal_contact_normals,_unit


def query_projected_support(xs,faces,xt,targets,pinball,query_nodes):
    xs=np.asarray(xs,float);xt=np.asarray(xt,float);faces=np.asarray(faces);targets=np.asarray(targets);query=np.asarray(query_nodes)
    if query.ndim!=1 or query.dtype.kind not in 'iu' or not len(query) or len(np.unique(query))!=len(query) or np.any(query<0) or np.any(query>=len(xs)):raise ValueError('Unique explicit in-surface query indices required')
    if not np.isfinite(pinball) or pinball<=0:raise ValueError('Positive original pinball required')
    ns=nodal_contact_normals(xs,faces);ray=_unit(ns[faces].sum(1));T=xt[targets]
    center=T.mean(1);radius=np.linalg.norm(T-center[:,None],axis=2).max(1);tree=cKDTree(center)
    nt=_unit(np.cross(T[:,1]-T[:,0],T[:,3]-T[:,0]));chosen=np.flatnonzero(np.isin(faces,query).any(1))
    num=np.zeros(len(xs));mass=np.zeros(len(xs));failures=[];pieces=[];coverage=[]
    for i in chosen:
        f=faces[i];S=xs[f];c=S.mean(0);sr=np.linalg.norm(S-c,axis=1).max()
        candidates=tree.query_ball_point(c,sr+float(radius.max())+pinball)
        candidates=[j for j in candidates if np.linalg.norm(center[j]-c)-sr-radius[j]<=pinball and nt[j]@ray[i]<-1e-12]
        total=0.
        for j in candidates:
            try:
                a,m,meta=integrate_quad_overlap(S,T[j],ray[i],ns[f],order=6)
                if not meta['points']:continue
                lo=meta['ray_distance_min_mm'];hi=meta['ray_distance_max_mm']
                if lo>pinball or hi<-pinball:continue
                if lo<-pinball or hi>pinball:raise ValueError('Partial pinball depth cut requires explicit integration')
                np.add.at(num,f,a);np.add.at(mass,f,m);total+=meta['projected_area'];pieces.append([int(i),int(j),meta['projected_area']])
            except ValueError as error:failures.append(dict(source_face=int(i),target_face=int(j),error=str(error)))
        source_area=sum(np.cross(S[k]-S[0],S[k+1]-S[0])@ray[i]/2 for k in [1,2]);value=total/source_area;coverage.append(value)
        if value>1+1e-6:failures.append(dict(source_face=int(i),error='Multiple projected layers',coverage=value))
    gap=np.full(len(query),np.nan);supported=mass[query]>0;gap[supported]=num[query[supported]]/mass[query[supported]]
    return dict(query_nodes=query.copy(),mass=mass[query],numerator=num[query],gap=gap,supported=supported,failures=failures,
        source_face_ids=chosen,coverage=np.array(coverage),overlap_pieces=np.array(pieces).reshape(-1,3))
