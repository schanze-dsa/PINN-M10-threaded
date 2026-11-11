"""First-increment diagnostic primitives. No reference solution access."""
import numpy as np
import tensorflow as tf
tf.keras.backend.set_floatx('float64')

SIGNS=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)

def hex_map(T,xi):
    v=1+xi[:,None,:]*SIGNS[None]
    N=np.prod(v,axis=2)/8
    d=np.stack([SIGNS[:,a][None]*np.prod(v[:,:,np.arange(3)!=a],axis=2)/8 for a in range(3)],axis=2)
    J=np.einsum('nki,nkj->nij',T,d)
    det=np.linalg.det(J)
    if np.any(det<=0):raise ValueError('Nonpositive hex quadrature Jacobian')
    return np.einsum('nk,nki->ni',N,T),det

def zero_history_friction(ds,p,mu,slto):
    ds=tf.convert_to_tensor(ds,tf.float64);p=tf.convert_to_tensor(p,tf.float64)
    a=tf.convert_to_tensor(slto,tf.float64);tf.debugging.assert_positive(a)
    norm=tf.linalg.norm(ds,axis=1)
    factor=tf.where(norm>a,1/tf.maximum(norm,tf.constant(1e-30,tf.float64)),tf.ones_like(norm)/a)
    return -tf.convert_to_tensor(mu,tf.float64)*tf.maximum(p,0.)[:,None]*ds*factor[:,None]

class Field(tf.keras.Model):
    def __init__(self,lo,hi,width=24,depth=3):
        super().__init__(dtype=tf.float64)
        self.center=tf.constant((np.array(lo)+hi)/2,tf.float64)
        self.scale=tf.constant(np.maximum((np.array(hi)-lo)/2,1.),tf.float64)
        self.hidden=[tf.keras.layers.Dense(width,activation='tanh',dtype=tf.float64) for _ in range(depth)]
        self.output_layer=tf.keras.layers.Dense(9,kernel_initializer='zeros',bias_initializer='zeros',dtype=tf.float64)
    def call(self,X):
        v=(X-self.center)/self.scale
        for layer in self.hidden:v=layer(v)
        y=self.output_layer(v);u=y[:,:3]*.01;s=y[:,3:]*100.
        stress=tf.stack([tf.stack([s[:,0],s[:,3],s[:,5]],axis=1),
                         tf.stack([s[:,3],s[:,1],s[:,4]],axis=1),
                         tf.stack([s[:,5],s[:,4],s[:,2]],axis=1)],axis=1)
        return u,stress

class Pressure(tf.keras.Model):
    def __init__(self,lo,hi,width=24):
        super().__init__(dtype=tf.float64)
        self.center=tf.constant((np.array(lo)+hi)/2,tf.float64)
        self.scale=tf.constant(np.maximum((np.array(hi)-lo)/2,1.),tf.float64)
        self.layers_= [tf.keras.layers.Dense(width,activation='tanh',dtype=tf.float64) for _ in range(2)]
        self.head=tf.keras.layers.Dense(1,kernel_initializer='zeros',bias_initializer=tf.keras.initializers.Constant(-7.),dtype=tf.float64)
    def call(self,X):
        y=(X-self.center)/self.scale
        for l in self.layers_:y=l(y)
        return tf.nn.softplus(self.head(y)[:,0])*100.
