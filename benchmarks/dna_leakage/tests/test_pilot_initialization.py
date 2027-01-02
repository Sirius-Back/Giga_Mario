import numpy as np
import pytest

from pilot_initialization import ARMS,ORIGINS,forecast,stop


def test_source_minimum_pairs_initializations():
    curves={(o,f,m):{e:dict(source_val=.1 if e in (3,4) else .3) for e in range(1,21)}
            for o in ORIGINS for f in ARMS for m in ("shared","ctcf")}
    assert stop(curves,"ctcf")==3
    curves["random","family","shared"][3].update(source_val=.4)
    assert stop(curves,"ctcf")==4
    with pytest.raises(ValueError):
        stop(curves,"atac")


def test_regression_is_fitted_on_validation_forecasts_only():
    x=np.array([[1.,0,0],[1,1,1],[1,0,1],[1,1,0]])
    table=dict(val=x,test=x,zsv=x)
    y=x[:,1:]*.25
    a,b=forecast(table,dict(val=y,test=y,zsv=1-y))
    assert a["r2"]==pytest.approx(1) and b["r2"]<0
    a,b=forecast(table,dict(val=y,test=y,zsv=np.ones_like(y)))
    assert a["r2"]==pytest.approx(1) and b["r2"]==""
    with pytest.raises(ValueError):
        list(forecast(dict(table,val=x*0),dict(val=y,test=y,zsv=y)))
