"""Executable unit tests of risk and dispatch primitives plus saved artefacts."""
import unittest
from run_experiment import *
class RiskTests(unittest.TestCase):
    def test_atom_fractional_tail(self):
        a=np.r_[np.zeros(9),10.]
        self.assertAlmostEqual(es(a,.85),10/1.5,places=10)
        self.assertAlmostEqual(es(np.array([1.,2.,3.,4.]),.625),(4+.5*3)/1.5)
    def test_signed_tail_cash_translation(self):
        x=np.array([-20.,-15.,-5.,2.,8.,9.,25.])
        self.assertAlmostEqual(low(x,.8),-es(-x,.8))
        self.assertAlmostEqual(es(x-15,.8),es(x,.8)-15)
        self.assertAlmostEqual(es(2*x,.8),2*es(x,.8))
    def test_comonotonic_and_subadditivity(self):
        x=np.array([-10.,0.,10.,20.]);y=np.array([10.,-6.,30.,2.])
        self.assertLessEqual(es(x+y,.5),es(x,.5)+es(y,.5)+1e-10)
        self.assertAlmostEqual(es(np.sort(x)+np.sort(y),.5),es(x,.5)+es(y,.5))
    def test_capital_quote(self):
        y=np.array([-15.,1.,4.,20.,30.]);a=3.;kappa=.25
        k=(y.mean()+kappa*low(y,.8))/(a*(1+kappa));u=y-a*k
        self.assertAlmostEqual(u.mean(),kappa*es(-u,.8))
    def test_annuity(self):
        d,a=annuity()
        self.assertAlmostEqual(a,.25*np.exp(-.0125)*(1-np.exp(-.5))/(1-np.exp(-.0125)))
class DispatchTests(unittest.TestCase):
    def test_two_interval_deterministic(self):
        t=2;cap=.5;step=.25;wear=20.;n=ngrid(cap,step)
        p=np.zeros((48,55),dtype=np.float64);p[1,:]=100
        trans=np.eye(11,dtype=np.float64);h=np.zeros(48)
        pol=np.empty((t,n,55),np.uint8);iv=np.empty(55)
        ret=LIB.solve_policy(t,cap,step,ETA,wear,trans,h,.45,QPROB,p,pol,iv)
        self.assertEqual(ret,n);expected=100*.5*ETA-20*.5
        self.assertAlmostEqual(iv[25],expected,places=8)
        states=np.array([[25,25]],dtype=np.uint8);out=np.empty((1,2));pf=np.empty(1)
        self.assertEqual(LIB.evaluate_policy(t,1,cap,step,ETA,states,p,pol,out),0)
        self.assertAlmostEqual(out[0,0]-wear*out[0,1],expected,places=8)
        LIB.evaluate_pf(t,1,cap,step,ETA,wear,states,p,pf)
        self.assertAlmostEqual(pf[0],expected,places=8)
    def test_probability_and_variance(self):
        self.assertTrue(np.allclose(P.sum(1),1))
        st=binom.pmf(np.arange(11),10,.5)
        self.assertTrue(np.allclose(st@P,st))
        self.assertAlmostEqual(float(st@(X**2)),45**2,places=6)
    def test_saved_invariants(self):
        d=json.loads((ROOT/'results'/'results.json').read_text())
        z=np.load(ROOT/'results'/'quarter_library.npz')
        pf=z['pf'];margin=z['mats'][:,:,:,:,0]-20*z['mats'][:,:,:,:,1]
        self.assertGreaterEqual(float((pf[None]-margin).min()),-1e-5)
        self.assertTrue(np.all(np.diff(z['values'],axis=0)<=1e-5))
        self.assertAlmostEqual(d['pair_outcomes'][1]['mean_npv'],-d['design']['annuity']*(d['rates']['perfect_foresight']-d['rates']['optimal']),places=5)
        for x in d['contract_grid']:
            if x['structure']=='gross' and x['lambda']==0 and x['kappa']==0:
                self.assertAlmostEqual(x['owner_ce_gain_per_year'],-x['mean_welfare_loss_per_year'],places=5)
        s=np.load(ROOT/'results'/'contract_scenarios.npz')
        self.assertAlmostEqual(es(s['optimal'].mean()-np.sort(s['margin_periods'],axis=0)@s['discount']),d['risk']['empirical_comonotonic_bound'],places=5)
if __name__=='__main__':unittest.main(verbosity=2)
