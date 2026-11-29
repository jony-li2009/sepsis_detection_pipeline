import importlib.util
from pathlib import Path
import pandas as pd
import pytest

spec=importlib.util.spec_from_file_location('compare_lookbacks',Path(__file__).resolve().parents[1]/'scripts/compare_lookbacks.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_common_comparison_excludes_extra_early_points():
    common=pd.DataFrame({'subject_id':[1,2,3,4],'stay_id':[1,2,3,4],
                         'prediction_time':pd.to_datetime(['2020-01-01 06:00']*4),
                         'y_1':[0,1,0,1],'p_1':[.1,.9,.2,.8]})
    early=common.iloc[:1].assign(prediction_time=pd.Timestamp('2020-01-01 03:00'),p_1=.99)
    shorter=pd.concat([early,common.assign(p_1=[.4,.6,.4,.6])],ignore_index=True)
    result=module.common_comparison([common,shorter],[1])
    assert result.windows.tolist()==[4,4]
    assert result.balanced_bce.iloc[0]<result.balanced_bce.iloc[1]
    bad=shorter.copy();bad.loc[1,'y_1']=1
    with pytest.raises(ValueError,match='labels disagree'):module.common_comparison([common,bad],[1])


def test_common_comparison_applies_identical_horizon_cutoff():
    common=pd.DataFrame({'subject_id':[1,2,3,4],'stay_id':[1,2,3,4],
                         'prediction_time':pd.to_datetime(['2020-01-01 06:00']*4),
                         'y_1':[0,1,0,1],'p_1':[.1,.9,1.,0.],
                         'valid_1':[True,True,False,False]})
    result=module.common_comparison([common,common.copy()],[1])
    assert result.windows.tolist()==[2,2]
    assert result.auprc.tolist()==[1,1]
    inconsistent=common.copy();inconsistent.loc[2,'valid_1']=True
    with pytest.raises(ValueError,match='eligibility differs'):
        module.common_comparison([common,inconsistent],[1])
