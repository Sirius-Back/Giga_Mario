"""Per-output diagnostics for the locked quantitative assay comparison."""
import numpy as np
from scipy.special import rel_entr
from scipy.stats import rankdata

from external_fit import ROLES

EVALUATION=("val","test","zsv")
STRATA=("1_9","10_19","20_plus")


def spearman(obs,pred):
    if len(obs)<2 or np.ptp(obs)==0 or np.ptp(pred)==0:
        return np.nan
    return float(np.corrcoef(rankdata(obs),rankdata(pred))[0,1])


def divergence(a,b):
    """Jensen-Shannon divergence in nats. The caller validates both distributions."""
    m=(a+b)*.5
    return (.5*(rel_entr(a,m)+rel_entr(b,m))).sum(-1)


def probability(x,mask):
    if not np.isfinite(x).all() or (x<0).any() or not np.allclose(x.sum(-1),mask,rtol=0,atol=1e-6):
        raise ValueError("Invalid distribution or coverage mask")


def describe(level,shape,ends,pred_level,pred_shape):
    """Rows for a single tissue and role. Repeated indices retain their multiplicity."""
    level,shape,pred_level,pred_shape=[np.asarray(z,dtype=np.float64) for z in
                                      (level,shape,pred_level,pred_shape)]
    ends=np.asarray(ends)
    if (level.ndim!=1 or not level.size or ends.shape!=level.shape or pred_level.shape!=level.shape
            or shape.shape!=(len(level),60) or pred_shape.shape!=shape.shape):
        raise ValueError("Expect one level and one 60-bin distribution per record")
    if (ends.dtype.kind not in "iu" or (ends<0).any() or not np.isfinite(level).all()
            or not np.isfinite(pred_level).all() or (level<0).any()
            or not np.array_equal(level>0,ends>0)):
        raise ValueError("Inconsistent level, predictions or raw coverage")
    probability(shape,ends>0)
    probability(pred_shape,1.)
    return level,shape,ends,pred_level,pred_shape


def mean_or_nan(x):
    return float(np.mean(x)) if len(x) else np.nan


def score(level,shape,ends,pred_level,pred_shape,roles):
    """Score independently chosen level and shape checkpoints on identical roles."""
    if set(roles)!=set(ROLES):
        raise ValueError("Missing or unexpected role")
    n=len(level)
    for indices in roles.values():
        idx=np.asarray(indices)
        if idx.ndim!=1 or idx.dtype.kind not in "iu" or not len(idx) or idx.min()<0 or idx.max()>=n:
            raise ValueError("Invalid role indices")
    if sum(len(set(v)) for v in roles.values())!=len(set(np.concatenate(list(roles.values())))):
        raise ValueError("Record crosses roles")
    values=[np.asarray(v) for v in (level,shape,ends,pred_level,pred_shape)]
    if any(v.ndim==0 or len(v)!=n for v in values):
        raise ValueError("Inconsistent number of forecasts")
    pieces={k:describe(*(v[indices] for v in values)) for k,indices in roles.items()}
    y,p,count,_,_=pieces["train"]
    mu=y.mean()
    base=p[count>0].mean(0) if np.any(count>0) else None
    level_out,shape_out={},{}
    for k in ROLES:
        obs,target,c,a,b=pieces[k]
        yes=c>0
        level_out[k]=float(np.square(obs-a).mean())
        level_out[k+"_null"]=float(np.square(obs-mu).mean())
        level_out[k+"_rho"]=spearman(obs,a)
        level_out[k+"_n"]=len(obs)
        shape_out[k+"_n"]=int(yes.sum())
        shape_out[k+"_empty_fraction"]=float((~yes).mean())
        loss=divergence(target[yes],b[yes])
        null=divergence(target[yes],base) if base is not None else np.full(len(loss),np.nan)
        uniform=divergence(target[yes],np.full(60,1/60.))
        shape_out[k]=mean_or_nan(loss)
        shape_out[k+"_null"]=mean_or_nan(null)
        shape_out[k+"_uniform"]=mean_or_nan(uniform)
        raw=c[yes]
        for tag,group in zip(STRATA,(raw<10,(raw>=10)&(raw<20),raw>=20)):
            name=k+"_"+tag
            shape_out[name+"_n"]=int(group.sum())
            shape_out[name]=mean_or_nan(loss[group])
            shape_out[name+"_null"]=mean_or_nan(null[group])
            shape_out[name+"_uniform"]=mean_or_nan(uniform[group])
    for result in (level_out,shape_out):
        gate=True
        for k in ROLES:
            skill=result[k]<result[k+"_null"]
            if k in EVALUATION:
                skill &= (result[k+"_rho"]>0 if result is level_out else result[k]<result[k+"_uniform"])
            result[k+"_pass"]=int(skill)
            gate &= skill
        result["pass_skill"]=int(gate)
        null=result["source_val_null"]
        result["selection_skill"]=1-result["source_val"]/null if null>0 else np.nan
        for role,name in (("val","gap"),("test","test_gap")):
            result[name]=result["zsv"]-result[role]
            result["absolute_"+name]=abs(result[name])
    return level_out,shape_out


def select_epoch(source_losses):
    """Use a fixed source-only mask across epochs. Never discard an epoch that failed."""
    y=np.asarray(source_losses,dtype=float)
    if y.ndim!=1 or not len(y) or (y<0).any() or np.isinf(y).any():
        raise ValueError("Invalid source losses")
    if np.isnan(y).all():
        return None
    if np.isnan(y).any():
        raise ValueError("Changing source mask")
    return int(np.argmin(y))+1


def matched(first,second):
    return bool(first["pass_skill"] and second["pass_skill"] and
                np.isfinite(first["selection_skill"]) and np.isfinite(second["selection_skill"]) and
                abs(first["selection_skill"]-second["selection_skill"])<=.05)
