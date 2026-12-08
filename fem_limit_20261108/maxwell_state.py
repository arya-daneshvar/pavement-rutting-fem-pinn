"""Dissipative bulk/shear Maxwell state update with explicit clock units.

This is a conditional constitutive candidate. LTPP elastic/modulus measurements
are not permanent-strain labels. eta and kappa have units Pa times the declared
clock unit; weighted-ESAL coefficients cannot be converted to Pa.s by assumption.
"""
import numpy as np

def mobility(eta,kappa):
    eta,kappa=np.broadcast_arrays(np.asarray(eta,float),np.asarray(kappa,float))
    if np.any(eta<=0) or np.any(kappa<=0) or np.any(np.isnan(eta)) or np.any(np.isnan(kappa)):raise ValueError('Positive viscosities required; infinity denotes elastic material')
    I=np.eye(3);J=np.ones((3,3))
    M=np.zeros((*eta.shape,6,6))
    M[...,:3,:3]=(I-J/3)/(2*eta[...,None,None])+J/(9*kappa[...,None,None])
    for i in range(3,6):M[...,i,i]=1/eta
    return M

def effective(C0,M,h):
    if not np.isfinite(h) or h<0:raise ValueError('Nonnegative finite clock increment required')
    return np.linalg.inv(np.linalg.inv(C0)+h*M)

def advance(C0,M,h,epsilon_new,p_old):
    C=effective(C0,M,h)
    sigma=np.einsum('...ij,...j->...i',C,epsilon_new-p_old)
    dp=h*np.einsum('...ij,...j->...i',M,sigma)
    return sigma,p_old+dp

def energy(C0,epsilon,p):
    elastic=epsilon-p
    return .5*np.real(np.einsum('...i,...ij,...j->...',elastic.conj(),C0,elastic))
