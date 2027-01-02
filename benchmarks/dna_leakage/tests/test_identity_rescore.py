import unittest

import numpy as np
from identity_paths import Trace, trace_rows
from independent_pairs import join
from identity_rescore import masked, protect, liver_labels, ROLES, location, verify_draws


class Identity(unittest.TestCase):
    def test_refit_protocol_and_incomplete_grid(self):
        run=dict(series="primary_refit",source="human",method="family",assay="atac",
                 draw="8",stage="selected")
        self.assertEqual(location("primary_refit",run),"0008_human_family")
        with self.assertRaises(ValueError):
            verify_draws([run])
        with self.assertRaises(KeyError):
            verify_draws([run,run])

    def test_trace_distinguishes_symbols_and_closes_blocks(self):
        uf=Trace()
        join(uf,"e:a","mouse:name")
        join(uf,"e:b","mouse:name")
        join(uf,"e:c","e:c")
        a=[dict(gene="a",role="test",block="old")]
        b=[dict(gene=g,species="mouse",symbol=g,block="new") for g in ("b","c")]
        links,groups=trace_rows(uf,a,b)
        self.assertEqual(len(set(groups)),1)
        self.assertEqual([r["prior_block"] for r in links],[1,0])
        self.assertEqual(links[1]["stable_path"],"")

    def test_repeated_draw_and_unassigned_contact(self):
        g=np.array(list("abcdexaex"))
        q={k:np.array([j]) for j,k in enumerate(ROLES)}
        q["zsv"]=np.array([5,6,6,7,8])
        keep,info=protect(g,q,5)
        self.assertEqual(keep.tolist(),[True,False,False,False,True])
        self.assertEqual((info["dropped"],info["z_train"],info["kept_groups"]),(3,2,1))
        q["zsv"]=np.array([1])
        with self.assertRaises(ValueError):
            protect(g,q,5)

    def test_matched_outputs_and_scalar_readout(self):
        y=np.array([[0,1],[1,0],[1,1]],dtype=float)
        def verify(p):
            z=np.square(y-p).mean()
            r={k+s:v for k in ROLES for s,v in (("",.1),("_null",1.),("_auc",.8))}
            r.update(zsv=z,gap=z-.1,pass_skill=1)
            mask=np.array([True,True,False])
            result=masked(y[:,:,None],p.squeeze(),.5,mask,r)
            self.assertAlmostEqual(result["zsv"],np.square(y[:2]-p[:2]).mean())
            self.assertAlmostEqual(result["gap"],result["zsv"]-.1)
            return result
        self.assertEqual(verify(y)["skill"],1)
        self.assertEqual(verify(np.array([[.2],[.8],[.9]]))["skill"],0)

    def test_liver_omission_changes_only_one_species(self):
        data={"mouse_labels":np.array([[[0,0],[1,1]]]),"human_labels":np.array([[[1],[1]]])}
        q={"train":np.array([0]),"zsv":np.array([0])}
        y,mu=liver_labels(data,q,dict(source="human",excluded="mouse",unit=1))
        self.assertEqual(y.shape,(1,1,2))
        self.assertEqual(y.sum(),0)
        self.assertEqual(mu,1)
