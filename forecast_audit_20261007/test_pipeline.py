import unittest
import numpy as np
import pandas as pd
from .run import fit_ridge, bundle_from, prior_exposures, BASIC
from .infer import predict
from ablation_study.wire_rut import wire_reference_depths, visit_wire_depths

class StrictPipelineTests(unittest.TestCase):
    def table(self):
        return pd.DataFrame([dict(section_id=f's{i}',anchor_mm=2+i,previous_anchor_mm=1+i,anchor_gap_years=1.,horizon_years=1.,trend_increment_mm=1.,target_mm=3+i) for i in range(4)])
    def test_bundle_replay(self):
        d=self.table();m=fit_ridge(d,BASIC,10.);b=bundle_from(m,BASIC,10.,d.section_id.tolist())
        for _,r in d.iterrows():
            payload={c:float(r[c]) for c in BASIC}
            self.assertAlmostEqual(predict(b,payload)['prediction_mm'],r.anchor_mm+m.predict(pd.DataFrame([payload]))[0],places=12)
    def test_outer_outcome_and_feature_cannot_affect_training(self):
        d=self.table();outer=d[d.section_id.eq('s3')].copy();train=d[d.section_id.ne('s3')]
        a=bundle_from(fit_ridge(train,BASIC,10.),BASIC,10.,train.section_id.tolist())
        d.loc[d.section_id.eq('s3'),['target_mm','anchor_mm']]=1e9
        train2=d[d.section_id.ne('s3')]
        b=bundle_from(fit_ridge(train2,BASIC,10.),BASIC,10.,train2.section_id.tolist())
        self.assertEqual(a,b);self.assertNotIn('s3',b['training_sections'])
    def test_future_columns_rejected(self):
        d=self.table();b=bundle_from(fit_ridge(d,BASIC,1.),BASIC,1.,d.section_id.tolist())
        p={c:float(d.iloc[0][c]) for c in BASIC};p['target_mm']=100
        with self.assertRaises(ValueError):predict(b,p)
    def test_future_annual_rows_do_not_change_origin_proxy(self):
        t=pd.DataFrame(dict(STATE_CODE=[1,1],SHRP_ID=['0001','0001'],YEAR=[1997,2001],KESAL_YEAR=[10.,1000.]))
        c=pd.DataFrame(dict(STATE_CODE=[1,1],SHRP_ID=['0001','0001'],YEAR=[1997,2001],MEAN_ANN_TEMP_AVG=[20.,99.],DAYS_ABOVE_32_C_YR=[2.,99.]))
        a=prior_exposures(t,c,1,'0001',pd.Timestamp('2000-06-01'),2.)
        t.loc[1,'KESAL_YEAR']=1e9;c.loc[1,'MEAN_ANN_TEMP_AVG']=1e9
        self.assertEqual(a,prior_exposures(t,c,1,'0001',pd.Timestamp('2000-06-01'),2.))
        self.assertEqual(a['traffic_kesal'],20.)
    def test_wire_sign_and_affine_invariance(self):
        x=np.array([-2.,-1.,0.,1.,2.]);z=np.array([0.,-4.,0.,-2.,0.])
        self.assertEqual(wire_reference_depths(x,z)['MAX'],4.)
        self.assertEqual(wire_reference_depths(x,z+3*x+7)['MAX'],4.)
    def test_station_means_before_maximum(self):
        rows=[]
        for name,z in [('a',[0,10,0,0,0]),('b',[0,0,0,10,0])]:
            for x,depth in zip([-2,-1,0,1,2],z):
                rows.append(dict(profile_id=name,section_id='s',target_date='2000-01-01',x_m=x,target_surface_depth_mm=depth,prediction_mm=depth))
        v=visit_wire_depths(pd.DataFrame(rows));self.assertEqual(v.observed_max_mean_wire_mm.iloc[0],5.)

if __name__=='__main__':unittest.main()
