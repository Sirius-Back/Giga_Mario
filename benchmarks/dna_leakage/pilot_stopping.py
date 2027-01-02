"""Separate changes in the learned filter contrast from source checkpoint selection."""
import argparse
from collections import defaultdict
from pathlib import Path

from encoder_common import ARCHS, KEY, collect, common, evaluate
from intervention import verified
from refit_ledger import require
from zsv import save

CROSS="ddd5ab8b9e3b974e4d2d95b3614a5dc08e2020e824eb981f125120fb5edb1e2c"
FIELDS=("zsv","gap","test_gap","absolute_gap","absolute_test_gap","val","test")
OUTCOMES=("zsv","absolute_gap","absolute_test_gap")
ARMS=("hf_w7_t25","family")


def pair(a,b):
    delta={k:a[k]-b[k] for k in FIELDS}
    learned=a["learned"] and b["learned"]
    distance=abs(a["skill"]-b["skill"])
    return dict(learned=int(learned),distance=distance,eligible=int(learned and distance<=.05),
                gain=int(all(delta[k]>0 for k in OUTCOMES)),**delta)


def analyze(h,f):
    """For any anchor e, selected = contrast(e) + change_H(e) - change_F(e)."""
    require(set(h)==set(f)==set(range(1,21)),"Incomplete trajectories")
    ah,af=[min(range(1,21),key=lambda e:x[e]["source_val"]) for x in (h,f)]
    chosen=pair(h[ah],f[af])
    for e in range(1,21):
        z=pair(h[e],f[e])
        record=dict(epoch=e,hf_stop=ah,family_stop=af,**z)
        record.update({"selected_"+k:v for k,v in chosen.items()})
        for k in FIELDS:
            dh=h[ah][k]-h[e][k]
            df=f[af][k]-f[e][k]
            require(abs(chosen[k]-z[k]-dh+df)<1e-12,"Incorrect selection contribution")
            record["change_hf_"+k]=dh
            record["change_family_"+k]=df
        yield record


def run(nt,ph,cross,out):
    info,matched=verified(cross)
    require(info["scores_sha256"]==CROSS,"Wrong eight-model reference")
    groups=defaultdict(dict)
    assignments={}
    for arch,path in zip(ARCHS,(nt,ph)):
        audit=collect(path,arch,groups,assignments)
        require(audit["scores_sha256"]==info[arch],"Different encoder pilot")
    index={tuple(r[k] for k in KEY+("arch","mode","method")):r for r in matched}
    require(len(index)==len(matched)==128 and len(groups)==16,"Incomplete panel")
    rows=[]
    for label,curves in sorted(groups.items()):
        assay=label[-1]
        shared=common(curves,assay)
        for arch in ARCHS:
            for mode in (assay,"shared"):
                series=[]
                for arm in ARMS:
                    key=arch,mode,arm
                    trace={e:evaluate(r) for e,r in curves[key].items()}
                    locked=index[label+key]
                    require(int(locked["epoch"])==shared and
                            all(abs(float(locked[k])-v)<1e-10 for k,v in trace[shared].items()),
                            "Common checkpoint changed")
                    series.append(trace)
                for r in analyze(*series):
                    rows.append(dict(zip(KEY,label),arch=arch,mode=mode,matched_epoch=shared,**r))
    require(len(rows)==1280,"Missing paired epoch")
    out.mkdir()
    save(out,rows,cross=CROSS,note="7/25 minus family. Epochs are dependent. Source-only stopping.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("nt","ph","cross","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
