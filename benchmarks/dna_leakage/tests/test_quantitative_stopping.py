from itertools import product
import unittest

import numpy as np

from quantitative_contrasts import comparisons
from quantitative_stopping import CHANNELS, ENDPOINTS, EPOCHS, MODES, common_epoch, reconcile, shared_rows


class CommonStopping(unittest.TestCase):
    def test_equal_weight_first_minimum_and_missing_curves(self):
        curves=np.full((4,EPOCHS),7.)
        curves[:,:3]=np.array([[2,1,1],[1,1,1],[1,1,1],[1,1,1]])
        self.assertEqual(common_epoch(curves),2)
        for invalid in (curves[:3],curves[:,:-1]):
            with self.assertRaises(ValueError):
                common_epoch(invalid)
        for bad in (np.nan,-1,np.inf):
            curves[0,0]=bad
            with self.assertRaises(ValueError):
                common_epoch(curves)
        self.assertIsNone(common_epoch(np.full_like(curves,np.nan)))

    def test_reconcile_selected_and_last(self):
        c=CHANNELS[0]
        rows,index,picks={},{},{}
        for e,k in zip(ENDPOINTS,(3,None)):
            if k:
                picks[c+"_"+e]=k
            for stage,i in (("selected",k),("last",EPOCHS)):
                r=dict(channel=c,endpoint=e,epoch=str(i) if i else "",test="0.8")
                if i:
                    index[c,e,i]=r.copy()
                rows[c,e,stage,"shared"]=(r,None,None)
        reconcile(index,picks,rows,"shared",[0])
        with self.assertRaises(ValueError):
            reconcile(index,{},rows,"shared",[0])
        index[c,"shape",EPOCHS]["test"]="0.9"
        with self.assertRaises(ValueError):
            reconcile(index,picks,rows,"shared",[0])

    def test_ignore_external_and_keep_missing_shape(self):
        arms=("hf_w7_t25","family")
        curves,rows={},{}
        for arm in arms:
            curves["a",arm]={m:{} for m in MODES}
            cell=rows["a",arm]={}
            for c,e in product(CHANNELS,ENDPOINTS):
                missing=c==CHANNELS[0] and e=="shape"
                for m in (c.split("_")[0],"shared"):
                    i=1 if arm=="family" and m=="shared" else 3
                    for k in range(1,EPOCHS+1):
                        loss=np.nan if missing else (k-i)**2
                        curves["a",arm][m][c,e,k]=dict(epoch=str(k),source_val=loss,zsv=-k)
                    r=dict(available="0" if missing else "1",epoch="" if missing else str(i))
                    cell[c,e,"selected",m]=(r,None,{})
        result=list(shared_rows(rows,curves,"a",arms))
        self.assertEqual(len(result),64)
        for _,(c,e,stage,m),r,_ in result:
            self.assertEqual(stage,"common")
            if c==CHANNELS[0] and e=="shape":
                self.assertEqual(r["epoch"],"")
            else:
                self.assertEqual((r["epoch"],r["zsv"]),("2",-2))
        self.assertEqual(rows["a","family"][CHANNELS[0],"level","selected","shared"][0]["epoch"],"1")

    def test_restricted_contrasts(self):
        primary=("hf_w7_t25","family")
        pairs=[r for r in comparisons(primary,"atac") if r[0]!="composition"]
        self.assertEqual(len(pairs),10)
        self.assertTrue(all(g[2] in primary for r in pairs for g in r[-1]))
