"""Head comparisons under fixed training orders and a source-skill caliper."""
import argparse
from pathlib import Path
from external_fit import MODELS,ROLES
from frozen_tissue import COHORT,EXTERNAL
from tissue_data import ASSAYS
from tissue_groups import DIRECTIONS
from intervention import verified
from zsv import save


def compare(t,u,v,w):
    # solo exposed, solo isolated, shared exposed, shared isolated
    def skill(r):
        return 1-float(r["source_val"])/float(r["source_val_null"])
    a,b,c,d=map(skill,(t,u,v,w))
    diff=max(abs(a-c),abs(b-d))
    comparable=min(a,b,c,d)>0 and diff<=.05
    learned=all(int(r["pass_skill"]) for r in (t,u,v,w))
    rec=dict(solo_exposed=a,solo_isolated=b,shared_exposed=c,shared_isolated=d,
             max_difference=diff,matched=int(comparable),learned=int(learned),usable=int(comparable and learned))
    for k in ("zsv","gap","test_gap","val","test"):
        i,j,h,l=[float(r[k]) for r in (t,u,v,w)]
        rec["interaction_"+k]=i-j-h+l
        rec["isolated_cost_"+k]=l-j
    return rec


def run(root,out):
    inputs={}
    records=[]
    for model in MODELS:
        path=root/"tissue_mlp" if model=="tissue_mlp" else root/"heads"/model
        meta,rows=verified(path)
        if meta["cohort"]!=COHORT or meta["external"]!=EXTERNAL or meta["model"]!=model:
            raise ValueError("Membership")
        inputs[model]=meta["scores_sha256"]
        for sp in DIRECTIONS:
            for a in ASSAYS:
                for stage in ("selected","last"):
                    def get(arm,mode):
                        r,=[s for s in rows if s["source"]==sp and s["allocation"]=="155400" and
                            s["method"]==arm and s["mode"]==mode and s["stage"]==stage and s["assay"]==a]
                        return r
                    for other in ("naive","hf_w7_t25"):
                        q=[get(m,mode) for mode in (a,"shared") for m in (other,"family")]
                        records.append(dict(model=model,source=sp,assay=a,stage=stage,
                                            reference=other,**compare(*q)))
    out.mkdir()
    save(out,records,external=EXTERNAL,cohort=COHORT,inputs=inputs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
