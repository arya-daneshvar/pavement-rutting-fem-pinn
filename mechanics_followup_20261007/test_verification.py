import unittest
import numpy as np
from .reference_repairs import q4_B,old_q4_B,generate,old_generate
from .mechanics import config,ExactManufactured,ManufacturedEnergyModel,manufactured_forcing,tensor
from pde_pinn_elastic.interface_research.src.mechanics import fields,equilibrium

class Verification(unittest.TestCase):
    def test_energy_lift_preserves_only_prescribed_boundary(self):
        c=config(2);model=ManufacturedEnergyModel(c);exact=ExactManufactured(c)
        for k,(a,b) in enumerate(model.layer_bounds_star):
            x=np.linspace(-model.width_star/2,model.width_star/2,21)
            z=np.linspace(a,b,21)
            outer=a if k==0 else b
            q=tensor(np.vstack([np.column_stack([x,x*0+outer]),np.column_stack([z*0-model.width_star/2,z]),np.column_stack([z*0+model.width_star/2,z])]))
            np.testing.assert_allclose(model.forward_layer(q,k).detach().numpy(),exact.forward_layer(q,k).detach().numpy(),atol=1e-12)
            interior=tensor(np.array([[.1,(a+b)/2]]))
            self.assertGreater(float(np.max(np.abs((model.forward_layer(interior,k)-exact.forward_layer(interior,k)).detach().numpy()))),1e-8)
    def test_skew_affine_patch_independently(self):
        coords=np.array([[0,0],[2,.3],[2.4,1.3],[.4,1.]])
        # ux=2x+3z, uz=5x+7z -> [exx,ezz,gamma]=[2,7,8]
        u=np.column_stack([2*coords[:,0]+3*coords[:,1],5*coords[:,0]+7*coords[:,1]]).ravel()
        np.testing.assert_allclose(q4_B(coords,.2,-.4)[0]@u,[2,7,8],atol=1e-12)
        self.assertGreater(np.max(np.abs(old_q4_B(coords,.2,-.4)[0]@u-[2,7,8])),.1)
    def test_rectangle_correction_does_not_change_reference(self):
        coords=np.array([[0,0],[2,0],[2,1],[0,1]])
        for xi,eta in ((0,0),(.2,-.4),(-.577,.577)):
            np.testing.assert_array_equal(q4_B(coords,xi,eta)[0],old_q4_B(coords,xi,eta)[0])
    def test_piecewise_side_integral_no_missing_interval(self):
        c=config(2); zi=.25/1.5
        old=old_generate(c,7103); fixed=generate(c,7103)
        def integrate(p):
            z=p.force_left[:,1]
            return sum(np.trapz(np.ones(np.sum(mask)),z[mask]) for mask in (z<=zi,z>=zi))
        self.assertLess(integrate(old),1.)
        self.assertAlmostEqual(integrate(fixed),1.,places=14)
    def test_layered_forcing_and_one_sided_traction(self):
        c=config(50); model=ExactManufactured(c)
        for k in (0,1):
            q=tensor(np.array([[.2,.1],[.3,.5]])); f=fields(model,q,k,c)
            np.testing.assert_allclose((equilibrium(f)+manufactured_forcing(q,k,c)).detach().numpy(),0,atol=1e-12)
            q=tensor(np.array([[.2,.25/1.5],[.3,.25/1.5]])); f=fields(model,q,k,c)
            np.testing.assert_allclose(f.displacement_star.detach().numpy(),0,atol=1e-12)
            np.testing.assert_allclose(f.stress_star[:,1:].detach().numpy(),[[1,0],[1,0]],atol=1e-12)

if __name__=='__main__':unittest.main()
