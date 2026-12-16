"""Numba acceleration of the explicitly specified sampled simulation; no fast-math."""
import numpy as np
from numba import njit

@njit(cache=True)
def thermal(T,tau,direction,eta,flux,p):
    ca,G,alpha,S,cosbeta,es,w,IR=p
    z=np.tanh(tau/w);chi=(1+direction*z)/2;dc=direction*(1-z*z)/(2*w)
    solar=(alpha-eta)*S*flux*cosbeta*chi
    td=np.empty(2)
    td[0]=(solar+IR-G*(T[0]-T[1])-es*(T[0]**4-81.))/ca
    td[1]=(IR+G*(T[0]-T[1])-es*(T[1]**4-81.))/ca
    tdd=np.empty(2)
    tdd[0]=(-G-4*es*T[0]**3)/ca*td[0]+G/ca*td[1]+(alpha-eta)*S*flux*cosbeta*dc/ca
    tdd[1]=G/ca*td[0]+(-G-4*es*T[1]**3)/ca*td[1]
    return td,tdd,dc

@njit(cache=True)
def heat_next(T,tau,direction,eta,flux,dt,p):
    k1=thermal(T,tau,direction,eta,flux,p)[0]
    k2=thermal(T+dt*k1/2,tau+dt/2,direction,eta,flux,p)[0]
    k3=thermal(T+dt*k2/2,tau+dt/2,direction,eta,flux,p)[0]
    k4=thermal(T+dt*k3,tau+dt,direction,eta,flux,p)[0]
    return T+dt*(k1+2*k2+2*k3+k4)/6

@njit(cache=True)
def projection(candidate,a,b,baseline,limits,rdiag):
    u=np.minimum(np.maximum(candidate,-limits),limits)
    if a@u<=b+1e-10:return u,0.,0.
    base=np.minimum(np.maximum(baseline,-limits),limits)
    if a@base<=b+1e-10:
        alpha=min(1.,max(0.,(b-a@base)/max(a@(u-base),1e-30)))
        return base+alpha*(u-base),1.,0.
    minv=-np.sum(np.abs(a)*limits)
    if minv>b+1e-10:return -limits*np.sign(a),1.,minv-b
    lo=0.;hi=1.
    for _ in range(60):
        test=np.minimum(np.maximum(candidate-hi*a/rdiag,-limits),limits)
        if a@test<=b:break
        hi*=2
    if a@test>b:return -limits*np.sign(a),1.,max(0.,minv-b)
    for _ in range(56):
        mid=(lo+hi)/2;test=np.minimum(np.maximum(candidate-mid*a/rdiag,-limits),limits)
        if a@test>b:lo=mid
        else:hi=mid
    return np.minimum(np.maximum(candidate-hi*a/rdiag,-limits),limits),1.,0.


@njit(cache=True)
def activity(td,dc):
    # SI units. Temperature rate scale 1 K/s, eclipse fraction rate scale 1/s.
    return np.sum((td/1.0)**2)+(0.3*dc/1.0)**2
