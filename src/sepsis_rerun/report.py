import json
from pathlib import Path
import pandas as pd
import yaml
from .common import OFFICIAL_DEFINITIONS, write_json


def build_report(c):
    root=Path(c['paths']['processed']);report=Path('report')
    specimens=c['cohort'].get('sepsis_specimens')
    specimen_rule=('All culture specimens are allowed.' if specimens is None else
                   'The selected event must use one of these culture specimens: '+', '.join(specimens)+'.')
    selection=c['cohort'].get('onset_selection','earliest_sofa')
    onset_rule=('The archived ordering selects the earliest suspected infection, then antibiotic, culture, and qualifying SOFA endtime.'
                if selection=='infection_first' else 'The earliest qualifying SOFA endtime is selected across infection episodes.')
    if c['cohort'].get('outcome_table'):
        onset_rule+=' Event assignments are preserved from the saved outcome table `'+c['cohort']['outcome_table']+'`; ties are not recomputed.'
    sections=['# Corrected rerun evidence','',
              'This report contains observed rerun artifacts. Original manuscript results have not been reused.','',
              'Prediction wording: **sepsis onset within the next X hours**.','',
              'Definition and historical-count investigation: [sepsis_definition_review.md](sepsis_definition_review.md). Blood specimen collection does not require a positive culture result.','',
              'Primary cohort: adults, ICU stays 6 hours–30 days, incident ICU sepsis. Onset is the selected qualifying SOFA endtime in the infection window (48 hours before through 24 hours after suspected infection). Baseline SOFA is assumed zero. '+onset_rule+' '+specimen_rule+' No control subsampling.','',
              'Vitals use documentation storetime, with charttime <= storetime, on admission-aligned 30-minute bins. All eligible pre-onset bins are retained. Missing values are masked and filled with zero only after training-only standardization.','',
              'Stage 2 predicts at exact lab storetime with a 24-hour latest-result lookback. Baseline labs obey identical availability and lookback rules. Events before the first Stage 1 bin are excluded and must be counted in reporting.','',
              'TFT is the PyTorch Forecasting backbone used as a current-time classifier: 1–12 observed encoder bins ending at t and a single decoder snapshot at t. It produces nine binary logits; no target is an input. This window construction produces one longitudinal window per eligible bin and avoids variable-length duplicate windows.','',
              'Stage 1 and baselines are selected by validation balanced BCE. Stage 2 is selected by balanced BCE on exact validation lab events. Thresholds are chosen on validation at a target sensitivity of 0.80 and locked before test.','',
              'For the common-bin workflow comparison, latest event-driven Stage 2 scores are held until another lab event or 24-hour expiry; otherwise Stage 1 scores are used. Exact-event metrics are separate. Held scores are not refreshed with intervening vitals; this policy must be described in the manuscript.','']
    if c['cohort'].get('definition') in OFFICIAL_DEFINITIONS:
        v=c['features']
        sections=['# Official MIMIC rerun evidence','',
                  'Publication performance results remain pending remote GPU training. Original manuscript results are not reused.','',
                  'Labels are reconstructed from the unchanged official sepsis SQL at commit `'+c['cohort']['official_commit']+'`, with only dataset references changed to versioned MIMIC-IV 3.1 concepts. All specimen types are retained. Baseline SOFA is assumed zero. Episode ordering is infection-first; prediction onset is the selected SOFA endtime.','',
                  'All positive, operational negative and unknown stay lists are exported before prediction exclusions. Unknown SOFA coverage is not treated as a negative label. The materialized official sepsis table has fewer stays than reconstruction; the discrepancy is documented in sepsis_definition_review.md.','',
                  f"Vitals are binned by **{v['vital_availability']}** on an admission-aligned 30-minute grid. Prediction times are bin ends. This primary clock assumes access to bedside observations at measurement time; documentation delays are audited. Labs become available at storetime and each variable expires after {v['lab_lookback_hours']} hours. Already available pre-ICU results within that interval are retained.",'',
                  f"The primary encoder requires {v['min_encoder_length']} bins and permits at most {v['max_encoder_length']} bins. Lookback duration is configurable and separate from the nine clinical horizons. Counts are log1p-transformed once; sources and static categories use learned embeddings. Clinical clipping follows draft Table 4. LSTM forward fill is restricted to its current encoder and preserves observed masks.",'',
                  'Stage 2 predicts at **every eligible bin after the first valid lab result**, using the refreshed current-bin latent of frozen Stage 1 weights. Lab expiry masks values; it does not deactivate Stage 2. Before lab activation the combined workflow uses Stage 1. No post-onset prediction is permitted.','',
                  'Shared patient splits are assigned before lookback/vital exclusions. Normalization uses training data only. Selection uses balanced validation BCE, and thresholds are locked on validation before test. Lookback eligibility counts are descriptive; best forecasting performance requires validation experiments.','']
    if c['cohort'].get('definition')=='official_precomputed':
        sections[4]='Labels are read directly from the official materialized table `'+c['cohort']['outcome_table']+'`. Its modification time, schema, component version and query provenance are retained. Labels and selected SOFA timestamps are preserved; the local pipeline does not recompute qualifying episodes. Prediction onset is the selected SOFA time. No additional specimen filter is applied. The earlier SQL reconstruction is preserved separately for comparison.'
        label_policy = 'Unlisted stays with SOFA coverage are operational negatives under this table definition; absent SOFA coverage is unknown.'
        if c['cohort'].get('reservation'):
            rule = c['cohort']['reservation']
            label_policy += f" The {rule['stays']:,} reconstruction-only stays are reserved for later prediction, assigned no primary positive/negative label, and excluded before patient splitting, normalization, fitting, validation and test. Their clinical status remains unresolved."
            label_policy += (' All stays from their patients are excluded.' if rule['exclude_other_patient_stays'] else ' Other eligible stays from their patients remain in the primary cohort by user decision; later analysis of the reserved stays must report patient overlap.')
        else:
            label_policy += ' The reconstruction-only positives are audited as a label disagreement, not adjudicated nonsepsis.'
        sections=[line.replace('All specimen types are retained.', 'No additional specimen filter is applied.').replace('Unknown SOFA coverage is not treated as a negative label.', label_policy) for line in sections]
    if c['features'].get('forecast_cutoff')=='icu_discharge':
        sections += ['Forecast eligibility is horizon-specific: **prediction time + horizon <= ICU discharge**. This applies to both positive and negative stays, including an observed onset inside an otherwise ineligible horizon. Targets remain binary; there is no third forecast class. Ineligible cells are excluded from class weights, training/validation loss, threshold selection, lookback comparison, test/clinical metrics and transition counts. The model produces all horizons at inference. ICU discharge and eligibility metadata are never model inputs. Encoder normalization uses histories contributing to at least one eligible training horizon.','']
    if c['features'].get('forecast_cutoff')=='negative_stays_discharge':
        sections += ['Predictions use every eligible rolling 30-minute point strictly before the fixed official onset, with a full configured lookback. For each horizon h, **y_h(t)=1 when 0 < onset-t <= h; otherwise 0**. All horizons of a valid pre-onset positive-stay window are eligible because its onset is observed. Positive windows are retained even when t+h exceeds later discharge. Negative stays contribute only when **t+h <= ICU discharge**. Targets remain binary; no third forecast class is introduced. Horizon eligibility governs class counts, losses, validation/threshold selection and all metrics. Neither discharge, onset nor eligibility metadata are model inputs. Stage 2 continues at every eligible post-lab point before onset.','']
    if (root/'manifest.json').exists():
        m=json.loads((root/'manifest.json').read_text())
        sections+=['Dataset ID: `'+m['dataset_id']+'`','Split ID: `'+m['split_id']+'`','']
    else:
        sections+=['**Data extraction and preparation are pending for this configuration.** Previously exported all-specimen data do not represent the blood-only cohort.','']
    for filename,label in [('cohort_flow.json','Cohort flow'),('onset_timing.json','Onset timing before cohort exclusions')]:
        p=root/filename
        if p.exists():sections+=['## '+label,'','```json',p.read_text().strip(),'```','']
    for filename,label in [('cohort_by_split.csv','Eligible training cohort by patient split'),('lookback_observed_eligibility.csv','Observed-vital history eligibility'),('target_prevalence.csv','Target prevalence and longitudinal validation diagnostics'),('vital_timing_audit.csv','Vital documentation delays'),('lab_timing_audit.csv','Lab reporting delays'),('lab_units.csv','Observed lab units')]:
        p=root/filename
        if p.exists() and p.stat().st_size>1:sections+=['## '+label,'',csv_markdown(pd.read_csv(p)),'']
    tables=[]
    for run in sorted(Path(c['paths']['runs']).glob('*')):
        if not run.is_dir():continue
        if (root/'manifest.json').exists():
            if not (run/'run.json').exists():continue
            if json.loads((run/'run.json').read_text()).get('dataset_id')!=m['dataset_id']:continue
        for f in sorted(run.glob('test_metrics*.csv')):
            x=pd.read_csv(f);x.insert(0,'run',run.name);x.insert(1,'evaluation',f.stem)
            tables.append(x)
    if tables:
        merged=pd.concat(tables,ignore_index=True)
        merged.to_csv(report/'rerun_metrics.csv',index=False)
        sections+=['## Test metrics','',csv_markdown(merged),'']
    else:sections+=['## Test metrics','','Pending corrected GPU training, fair baseline search, locked thresholds, and patient-cluster confidence intervals. No publication performance claim can yet be made.','']
    sections+=['## Manuscript changes required','',
               '- Replace both conflicting patient totals (58,806 and 61,488) with the audited count. Positive and negative patient counts can overlap because one patient may have both stay types.','- Replace “X hours before onset” with “onset within the next X hours.”','- Replace validation weighted BCE checkpoint selection with balanced BCE; training uses a separate positive weight for each horizon.','- Describe exact laboratory storetime, delay audit, lookback, and the operational risk-holding policy.','- State the configured specimen restriction and event selection rule: '+onset_rule,'- Revise the feature list to match normalization.json, including shock index, pulse pressure, measurement counts, masks and source codes. Source codes are treated as numeric inputs in this rerun.','- Report the analyzed population, exclusions and prevalence; do not carry over old AUPRC tables.','- State that shared derived concepts are versioned source tables, with modification dates saved in source_schema.json; they are not independently rebuilt here.','- Recompute SHAP after final model selection. This optional analysis is not completed by the primary runner.','']
    if c['cohort'].get('definition') in OFFICIAL_DEFINITIONS:
        sections=[line.replace('the operational risk-holding policy','per-bin Stage 2 recomputation and per-variable expiry').replace('Source codes are treated as numeric inputs in this rerun.','Measurement sources are categorical embeddings in this rerun.') for line in sections]
    (report/'rerun_evidence.md').write_text('\n'.join(sections))
    # Keep the editor's original checklist intact; create a separate evidence-oriented status.
    original=yaml.safe_load((report/'sepsis_rerun_checklist.yaml').read_text())
    data_pass=(root/'preflight.json').exists()
    checks=[]
    for item in original['final_preflight_checks']:
        text=item['check']
        if any(s in text for s in ['Stage 1 contains','Stage 2 uses','min_prediction_length','patient IDs','Target prevalence','Single-stage lab']):
            status='verified_data' if data_pass else 'implemented_pending_real_data_preflight'
        elif 'retrained' in text:
            status='pending_corrected_gpu_training_and_cache'
        else:status='pending_manuscript_revision'
        checks.append({'check':text,'required':item['required'],'status':status})
    write_json(report/'rerun_status.json',{'checks':checks,'test_performance':'available' if tables else 'pending',
                                         'optional_SHAP':'pending','report':'report/rerun_evidence.md'})
    print('Wrote report/rerun_evidence.md and report/rerun_status.json',flush=True)


def csv_markdown(f):
    def render(x):
        if pd.isna(x):return '—'
        if isinstance(x,float):return f'{x:.6g}'
        return str(x).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(str,f.columns))+' |','| '+' | '.join(['---']*len(f.columns))+' |']+
                     ['| '+' | '.join(render(x) for x in row)+' |' for row in f.itertuples(index=False,name=None)])
