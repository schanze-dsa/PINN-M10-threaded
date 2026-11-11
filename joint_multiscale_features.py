"""Optional raw-coordinate/Fourier input map and exact learned-weight lift.

No FEM fields, fitted frequencies, output projection, or change to contact laws.
Frequencies are cycles per two normalized-coordinate units (sin(pi*f*x)).
"""
import numpy as np


def checked_frequencies(frequencies):
    a=np.asarray(frequencies,float)
    if a.ndim!=1 or not np.isfinite(a).all() or np.any(a<=0) or len(np.unique(a))!=len(a):
        raise ValueError('Distinct finite positive explicit feature frequencies required')
    return tuple(float(f) for f in a)


def parameter_count(pair_count,hidden,gauge_count,frequencies=()):
    frequencies=checked_frequencies(frequencies)
    if isinstance(pair_count,bool) or not isinstance(pair_count,(int,np.integer)) or pair_count<1 or not hidden or any(isinstance(h,bool) or not isinstance(h,(int,np.integer)) or h<1 for h in hidden):
        raise ValueError('Explicit positive pair count and hidden widths required')
    if isinstance(gauge_count,bool) or not isinstance(gauge_count,(int,np.integer)) or gauge_count<0:raise ValueError('Nonnegative gauge count required')
    return pair_count*sum((a+1)*b for a,b in zip((3+6*len(frequencies),)+tuple(hidden),tuple(hidden)+(3,)))+gauge_count


def lift_raw_parameters(parameters,*,pair_count,hidden=(24,24),gauge_count,frequencies):
    """Embed every old pair function exactly; added input weights start at zero."""
    frequencies=checked_frequencies(frequencies);expected=parameter_count(pair_count,hidden,gauge_count)
    x=np.asarray(parameters,float)
    if x.shape!=(expected,) or not np.isfinite(x).all():raise ValueError('Complete finite raw-coordinate parameter vector required')
    width=hidden[0];per_pair=(expected-gauge_count)//pair_count;parts=[]
    for i in range(pair_count):
        old=x[i*per_pair:(i+1)*per_pair]
        w=np.zeros((3+6*len(frequencies),width));w[:3]=old[:3*width].reshape(3,width)
        parts.extend([w.ravel(),old[3*width:]])
    if gauge_count:parts.append(x[-gauge_count:])
    return np.concatenate(parts).copy()


def parameters_for_features(parameters,*,source_frequencies=(),frequencies=(),pair_count,hidden=(24,24),gauge_count):
    source=checked_frequencies(source_frequencies);target=checked_frequencies(frequencies)
    x=np.asarray(parameters,float)
    if x.shape!=(parameter_count(pair_count,hidden,gauge_count,source),) or not np.isfinite(x).all():
        raise ValueError('Parameters do not match their declared source architecture')
    if source==target:return x.copy()
    if source:raise ValueError('Changing an existing Fourier map requires an explicit new transport')
    return lift_raw_parameters(x,pair_count=pair_count,hidden=hidden,gauge_count=gauge_count,frequencies=target)


def force_chart_for_features(chart,*,frequencies=(),pair_count,hidden=(24,24),gauge_count):
    result={k:np.array(v,copy=True) for k,v in chart.items()}
    result['base_parameters']=parameters_for_features(chart['base_parameters'],
        source_frequencies=chart.get('feature_frequencies',()),frequencies=frequencies,
        pair_count=pair_count,hidden=hidden,gauge_count=gauge_count)
    target=checked_frequencies(frequencies)
    if target:result['feature_frequencies']=np.asarray(target)
    else:result.pop('feature_frequencies',None)
    return result
