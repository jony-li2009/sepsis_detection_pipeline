"""Separate cohort label counts, history eligibility and model performance."""
from pathlib import Path
import numpy as np
import pandas as pd

CANDIDATE_BINS=[2,4,6,12,24,48]


def label_history_report(f,root):
    seconds=(f.outtime.where(f.onset_time.isna(),f.onset_time)-f.intime).dt.total_seconds()
    bins=np.floor(seconds/1800).fillna(0).astype('int64')
    bins-=((f.onset_time.notna()) & (seconds%1800==0)).astype('int64')
    rows=[]
    for population,z in [('all_labeled_stays',f[f.positive.notna()]),('before_local_vital_checks',f[f.exclusion_reason=='eligible'])]:
        for h in CANDIDATE_BINS:
            eligible=bins.loc[z.index]>=h
            g=z[eligible]
            rows.append({'population':population,'history_bins':h,'history_hours':h*.5,
                         'positive_stays':int((g.positive==1).sum()),'negative_stays':int((g.positive==0).sum()),
                         'positive_excluded':int(((z.positive==1)&~eligible).sum()),
                         'theoretical_prediction_windows':int((bins.loc[g.index]-h+1).sum()),
                         'scope':'Duration/grid only; not yet observed-vital or lab eligibility'})
    pd.DataFrame(rows).to_csv(Path(root)/'lookback_duration_eligibility.csv',index=False)
    positives=f[f.positive==1].copy()
    positives['hours_before_onset']=(positives.onset_time-positives.intime).dt.total_seconds()/3600
    positives[['subject_id','stay_id','hours_before_onset','exclusion_reason']].to_parquet(Path(root)/'positive_history_duration.parquet',index=False)
