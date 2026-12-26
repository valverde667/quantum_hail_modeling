import unittest
from fractions import Fraction
import numpy as np
from reproduce import (ROOT, reconstruct, parameters, lookup, moments, calibrate, risk, simulate)
class TestClassicalValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw,df=reconstruct()
        cls.df=df.dropna()
        cls.c,cls.r,cls.p,cls.s,cls.w,cls.wp=parameters(cls.df)
    def test_data_exact(self):
        self.assertEqual(len(self.raw),1257)
        self.assertEqual(len(self.df),1253)
        self.assertEqual(len(self.c),45)
        self.assertFalse(self.raw.EVENT_ID.duplicated().any())
        self.assertEqual(self.s.tolist(),sorted(self.df.MAGNITUDE.unique()))
        for v,p in zip(self.s,self.w):
            self.assertAlmostEqual(p,(self.df.MAGNITUDE==v).mean())
    def test_count(self):
        self.assertAlmostEqual(self.r*(1-self.p)/self.p,self.c.mean())
        self.assertAlmostEqual(self.r*(1-self.p)/self.p**2,self.c.var())
        self.assertAlmostEqual(self.wp.sum(),1)
    def test_lookup_order_independent(self):
        s=[.75,2.,3.,5.]
        np.testing.assert_array_equal(lookup(s),[0,.1,.4,.9])
        np.testing.assert_array_equal(lookup(s[::-1])[::-1],lookup(s))
        old=np.vectorize(lambda x:0 if x<2 else .1)
        np.testing.assert_array_equal(old([1,2]),[0,0])
    def test_analytic(self):
        mu=lookup(self.s)
        m=moments(self.r,self.p,self.w,mu,mu*0)
        self.assertAlmostEqual(m['annual_mean'],.62,places=12)
        self.assertAlmostEqual(m['annual_variance'],.44189032753469837,places=12)
        self.assertAlmostEqual(m['annual_zero'],.16790556,places=7)
        g=moments(self.r,self.p,self.w,(2+.3*self.s)*100*np.exp(.8*self.s),(2+.3*self.s)*(100*np.exp(.8*self.s))**2)
        self.assertAlmostEqual(g['annual_mean'],25041.97637599892)
    def test_exact_compound_lookup(self):
        from lookup_exact import compound_lookup
        ref=compound_lookup(self.r,self.p,self.s,self.w)
        self.assertAlmostEqual(ref["mean"],.62)
        self.assertEqual(ref["var95"],1.9)
        self.assertAlmostEqual(ref["es95"],2.5577812405139864)
        self.assertLess(ref["omitted_mass_chernoff"],1e-15)
    def test_historical_pmf_mismatch(self):
        old=self.df.MAGNITUDE.unique()
        self.assertFalse(np.array_equal(old,self.s))
        m=(2+.3*old)*100*np.exp(.8*old)
        v=(2+.3*old)*(100*np.exp(.8*old))**2
        wrong=moments(self.r,self.p,self.w,m,v)
        self.assertAlmostEqual(wrong['annual_mean'],80963.52115159156)
        self.assertAlmostEqual(wrong['annual_sd'],71955.6679501519)
    def test_stale_gamma_scale(self):
        mu=lookup(self.s)
        k_old=.015396273236415356
        stale=.0691*mu/k_old
        self.assertFalse(np.allclose(stale,mu))
        self.assertAlmostEqual(moments(self.r,self.p,self.w,stale,.0691*(mu/k_old)**2)['annual_mean'],2.782621439756593)
        np.testing.assert_allclose(.0691*(mu/.0691),mu)
    def test_calibration_and_feasibility(self):
        mu=lookup(self.s); base=moments(self.r,self.p,self.w,mu,mu*0)
        with self.assertRaises(ValueError):calibrate(self.r,self.p,self.w,mu,base['annual_variance'])
        with self.assertRaises(ValueError):calibrate(self.r,self.p,self.w,mu,.1)
        k,t=calibrate(self.r,self.p,self.w,mu,17.29)
        np.testing.assert_allclose(k*t,mu,rtol=1e-15)
        self.assertAlmostEqual(moments(self.r,self.p,self.w,k*t,k*t*t)['annual_variance'],17.29)
        self.assertTrue(np.all(t[mu==0]==0))
    def test_atoms_fractional_and_strict(self):
        # 95% VaR=1, ES includes one observation at the boundary and one extreme.
        x=np.array([0]*20+[1]*19+[9],float)
        m=risk(x)
        self.assertEqual(m['var95'],1.)
        self.assertEqual(m['es95'],5.)
        self.assertEqual(m['legacy_strict_tvar95'],9.)
        self.assertEqual(risk(np.ones(5))['es95'],1.)
        self.assertIsNone(risk(np.ones(5))['legacy_strict_tvar95'])
        self.assertAlmostEqual(risk([1,2,3],Fraction(1,2))['es95'],8/3)
    def test_rng_and_theory(self):
        args=(self.r,self.p,self.s,self.w,self.wp)
        x=simulate(*args,'lookup',20000,seed=42)
        y=simulate(*args,'lookup',20000,seed=42)
        z=simulate(*args,'lookup',20000,seed=43)
        np.testing.assert_array_equal(x,y)
        self.assertFalse(np.array_equal(x,z))
        self.assertLess(abs(x.mean()-.62),5*x.std()/np.sqrt(len(x)))
        self.assertTrue((x>=0).all())
        self.assertTrue(np.allclose(x*10,np.round(x*10)))
        for mode,k,theta in [('unscaled',None,None),('scaled',.0691,lookup(self.s)/.0691)]:
            x=simulate(*args,mode,10000,k,theta)
            np.testing.assert_array_equal(x,simulate(*args,mode,10000,k,theta))
            self.assertTrue((x>=0).all())
    def test_zero_severity(self):
        # A size distribution entirely below lookup threshold produces exact zeros.
        x=simulate(self.r,self.p,np.array([1.]),np.array([1.]),self.wp,'scaled',1000,.0691,np.array([0.]))
        self.assertTrue((x==0).all())
if __name__=='__main__': unittest.main()
