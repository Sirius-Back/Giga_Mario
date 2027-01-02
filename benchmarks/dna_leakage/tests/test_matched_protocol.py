import unittest

from matched_protocol import matched,audit_coordinates,REQUIRED,ROLES


class Matching(unittest.TestCase):
    def test_budget(self):
        x=dict.fromkeys(REQUIRED,"fixed")
        x.update(protocol="common",selection="source_val",scaler_fit="train",updates=50,
                 shift=0,input_bp=300,scored_bp=300,search_trials=1,training_mode="readout",
                 pretraining_scope="unknown")
        self.assertEqual(matched(x,x),"supervised roles only")
        for key,value in dict(protocol="native",selection="test",scaler_fit="val",updates=51,shift=5,
                              input_bp=301,scored_bp=299,search_trials=3,pretraining_scope="excluded",
                              role_digest="other",training_mode="full",assembly=None).items():
            with self.assertRaises(ValueError):
                matched(x,dict(x,**{key:value}))

    def test_flanks(self):
        rows=[dict(start=i*400,species="human",chrom="chr1") for i in range(len(ROLES))]
        q={k:[i] for i,k in enumerate(ROLES)}
        audit_coordinates(rows,q,300,50)
        with self.assertRaises(ValueError):
            audit_coordinates(rows,q,300,51)
