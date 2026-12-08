"""Reviewable evidence map and independent saved-material-score verification."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from material_screen import predict, measured, diagnostics, SOURCE

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'fem_validation_29_AA01_CN2_201804_202212'

def main():
    inv=pd.read_csv(BASE/'TABLE_INVENTORY.csv').fillna('')
    # Read every existing section extract to verify its current row count/key;
    # this is cache verification, not a new Access database extraction.
    checks=[]
    for r in inv.itertuples():
        if not r.extract:
            continue
        p=ROOT/r.extract
        data=pd.read_csv(p,low_memory=False,dtype=str).fillna('')
        state=pd.to_numeric(data.STATE_CODE,errors='raise') if 'STATE_CODE' in data else pd.Series(dtype=float)
        ok=len(data)==int(r.section_rows) and len(state)==len(data) and state.eq(29).all() and data.SHRP_ID.isin(['AA01','AA00']).all()
        checks.append(dict(table=r.table,path=r.extract,rows=len(data),section_AA01_rows=int(data.SHRP_ID.eq('AA01').sum()),project_AA00_rows=int(data.SHRP_ID.eq('AA00').sum()),key_and_count_pass=bool(ok),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    pd.DataFrame(checks).to_csv(HERE/'VERIFIED_SECTION_EXTRACTS.csv',index=False)
    assert checks and all(x['key_and_count_pass'] for x in checks)
    inv['join_requirement']=np.where(inv.status.eq('NO_DIRECT_SECTION_KEY'),'indirect/master/station/project join must be checked; not evidence of absence',np.where(inv.status.eq('FOUND'),'section/project rows available; consult separate AA01/AA00 counts; construction/date/measurement flags still required','no direct section rows in this cached SDR39 query; ancillary/project data not excluded'))
    inv.to_csv(HERE/'ALL_TABLE_EVIDENCE_MAP.csv',index=False)
    sources=[BASE/'TABLE_INVENTORY.csv',SOURCE,HERE/'PROTOCOL.md',HERE/'material_screen.py',Path(__file__)]
    (HERE/'SOURCE_SEAL.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2))
    data=pd.read_csv(SOURCE)
    scores=pd.read_csv(HERE/'material_001/SCORES.csv')
    saved=pd.read_csv(HERE/'material_001/HELDOUT_PREDICTIONS.csv')
    models=json.loads((HERE/'material_001/MODELS.json').read_text())
    for r in scores.itertuples():
        part=data[data.LAYER_NO.eq(r.layer)]
        if r.split=='all_data_fit':
            model=models[str(r.layer)]
        else:
            if r.split=='whole_specimen':
                part=part[part.TST_ID.eq(int(r.heldout))]
            else:
                b=np.argmin(abs(part.TEST_TEMPERATURE.to_numpy()[:,None]-np.array([5,20,45])),axis=1)
                part=part.loc[b==[5,20,45].index(int(r.heldout))]
            model=models[f'{r.layer}_{r.split}_{r.heldout}']
        recomputed=diagnostics(measured(part),predict(model,part))
        for key in ['median_modulus_relative_error','phase_MAE_deg','complex_relative_RMSE']:
            assert np.isclose(recomputed[key],getattr(r,key),rtol=1e-10,atol=1e-10)
    # Independent analytic check of the design convention: one branch at
    # omega*tau=1 gives half its strength in both storage and loss modulus.
    from material_screen import design, TAU
    k=int(np.argmin(abs(np.log10(TAU))))
    fixture=pd.DataFrame(dict(TEST_TEMPERATURE=[20.],TEST_FREQUENCY=[1/(2*np.pi*TAU[k])]))
    assert abs(design(fixture,[12.,100.])[0,k+1]-(.5+.5j))<1e-14
    # Explicitly preserve the native frequency that summary tables rounded.
    assert .1 in set(data.TEST_FREQUENCY)
    held=scores[scores.split.eq('whole_specimen')]
    temp=scores[scores.split.eq('within_specimen_temperature_block')]
    fig, axes=plt.subplots(1,2,figsize=(10,4))
    for layer,g in saved.groupby('layer'):
        axes[0].scatter(g.measured_modulus_MPa,g.predicted_modulus_MPa,s=16,label=f'Layer {layer}')
        axes[1].scatter(g.measured_phase_deg,g.predicted_phase_deg,s=16)
    axes[0].plot([10,40000],[10,40000],'k--',lw=1)
    axes[0].set(xscale='log',yscale='log',xlabel='Measured modulus (MPa)',ylabel='Withheld prediction (MPa)')
    axes[1].plot([0,90],[0,90],'k--',lw=1)
    axes[1].set(xlabel='Measured phase (degrees)',ylabel='Withheld prediction (degrees)')
    axes[0].legend();fig.suptitle('Recoverable mixture model: all withheld blocks, including failures')
    fig.tight_layout();fig.savefig(HERE/'MATERIAL_HOLDOUTS.png',dpi=160);plt.close(fig)
    verification=dict(cached_inventory_tables=len(inv),cached_direct_found_tables=int(inv.status.eq('FOUND').sum()),current_extracts_verified=len(checks),all_extract_keys_and_counts_pass=True,saved_score_recomputation_pass=True,single_branch_analytic_check_pass=True,whole_specimen_passes=int(held.screening_pass.sum()),whole_specimen_tests=len(held),temperature_block_passes=int(temp.screening_pass.sum()),temperature_block_tests=len(temp),new_field_trajectories=0,profile_fits=0,goal_complete=False)
    (HERE/'VERIFICATION.json').write_text(json.dumps(verification,indent=2))
    text=f'''# Measured-profile FEM limit campaign — stage 1

8 November 2026. The goal remains active and incomplete. No new profile-matching FEM has yet been qualified. This first executed stage checks the richest local laser case, 29-AA01 CN2, and replaces a possible generic recoverable-modulus assumption with a tested material candidate. All historical failed FEM gates remain failed.

## Evidence coverage

The existing section audit inventories {len(inv)} tables across 45 local SDR39 databases. All {len(checks)} nonempty section/project extracts were reread now and their counts, section/project keys and hashes checked; AA01 and AA00 row counts remain separate. `ALL_TABLE_EVIDENCE_MAP.csv` includes every table and marks indirect joins explicitly. This verifies the cached extraction; it does not re-extract the Access files or establish that every public LTPP file is present. Current direct section queries have no GPR or SMP records. Indirect material tests, project AA00 traffic and virtual weather must remain separate joins. The historical SQL backcalculated-layer decoding ambiguity remains unresolved.

The available case has four laser visits, 3,297,392 measured profile points, 499 longitudinal stations per visit, seven recorded layers, 108 linked mixture tests from nine specimens, 1,056 FWD drops, binder MSCR records, project traffic and ambient weather. These are availability counts from the existing case audit, not proof that every row is usable for the selected construction/date interval. Processed normalized laser elevations require the documented spatial filter and native shoulder-offset coordinates. Repeat physical registration and per-visit XML/control metadata remain unresolved. No outcome-driven recentering/stretching is allowed.

## New executed material screen

A nonnegative generalized-Maxwell spectrum plus bounded WLF shift was fitted to native complex mixture modulus, preserving the original 0.1 Hz frequency. Each fit used only its declared training rows. Native quality fields are retained in the source; this first screen includes all linked records and does not certify laboratory quality. The model describes recoverable linear response and has no permanent-deformation state.

All six whole-specimen surface-layer (layer 7) tests pass the predeclared screen: median modulus-relative errors range from {held.median_modulus_relative_error.min()*100:.2f}% to {held.median_modulus_relative_error.max()*100:.2f}%; phase MAE ranges from {held.phase_MAE_deg.min():.2f} to {held.phase_MAE_deg.max():.2f} degrees. These are within-section specimen holdouts, not independent pavement or field validation. All-data fitting scores are not validation scores.

Layers 3, 4 and 6 each have one specimen. Only {int(temp.screening_pass.sum())}/{len(temp)} within-specimen temperature-block tests pass; large extrapolation errors are preserved. Layer 5 has no linked mixture tests. Neither successful all-data fits nor nonnegative coefficients justify promoting those layers as independently validated. The spectrum is one admissible parameterization; its individual branches are not proven identifiable.

![All withheld material predictions](MATERIAL_HOLDOUTS.png)

Saved scores were independently recomputed from fitted coefficients and source rows. Nonnegative strengths, positive relaxation times and monotone nonnegative relaxation were checked; an independent one-branch harmonic fixture verifies the complex-modulus convention. Numerical passivity does not establish physical transfer or irreversible accumulation.

## Next FEM work

1. Resolve the permitted profile-calibration scope. Until then, no measured-profile fitting is performed.
2. Use FWD loads and measured surface response to constrain recoverable layer uncertainty with source quality, load/rate and temperature checks; retain missing layer-5 and unbound behavior as uncertainty. FWD cannot identify permanent mobility by itself.
3. Declare a new resource/solver protocol and repair or replace the failed spatial/cycle/domain formulation. Qualify independent material-point loading/rest tests, mesh/time/domain/recovery response, contact forces, force equilibrium and energy before field inversion.
4. Recover public ancillary laser images/metadata and traffic coverage/units where accessible. A failed search or cached absence is not a claim of global unavailability.
5. Only after the applicable gates, compare a native-coordinate signed-profile FEM reconstruction/calibration with later-survey testing. Keep retrospective reconstruction, conditional progression and strict no-profile-input prediction separate. Include full-profile errors, heave, layer uncertainty and station-first wire metrics. Surface agreement does not prove the internal strain field.

New field trajectories: 0. Profile-fit calls: 0. PINN training calls: 0. The closest defensible measured-profile FEM has not yet been achieved; this report records a verified first increment, not an absolute-limit claim.

Public references checked for this campaign: [FHWA transverse profile viewer](https://infopave.fhwa.dot.gov/Media/TransverseProfileViewer), [FHWA profile manual](https://www.fhwa.dot.gov/publications/research/infrastructure/pavements/21096/index.cfm), [InfoPave ancillary data](https://infopave.fhwa.dot.gov/Data/AncillaryDataSelection). No ancillary retrieval is claimed here.
'''
    (HERE/'REPORT.md').write_text(text)
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
