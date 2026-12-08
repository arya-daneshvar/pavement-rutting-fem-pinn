from pathlib import Path
import json
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent;M=P/'model_002';E=P/'evaluation_002'
def table(a):
 def v(x):return f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x)
 return '| '+' | '.join(a.columns)+' |\n| '+' | '.join(['---']*len(a.columns))+' |\n'+'\n'.join('| '+' | '.join(v(x) for x in row)+' |' for row in a.itertuples(index=False,name=None))
def link(label,p):return f'[{label}](<{p.resolve()}>)'

def main():
 check=json.loads((E/'VERIFICATION.json').read_text());scope=json.loads((P/'SCOPE_DECISION.json').read_text())
 if not(check['artifact_verification_pass'] and scope['progression_pass']):raise RuntimeError('artifact/progression verification incomplete')
 met=pd.read_csv(E/'METRICS.csv');params=pd.read_csv(M/'PARAMETERS.csv');original=pd.read_csv(P/'evaluation_001/METRICS.csv');sections=pd.read_csv(E/'SECTION_METRICS.csv');F=met.set_index('model');fe=F.loc['FEM_bounded_last_anchor','RMSE_mm'];persistence=F.loc['persistence','RMSE_mm'];old=original[(original.split=='evaluation')&(original.model=='FEM_primary')].RMSE_mm.iloc[0];caps=params[['section','unconstrained_c','primary_c','cap_active','primary_checkpoint_max_abs_ep_zz']].copy();caps['primary_checkpoint_max_abs_ep_zz']*=100;caps=caps.rename(columns={'primary_checkpoint_max_abs_ep_zz':'max_saved_GP_strain_percent'})
 text=f'''# MnROAD FEM result: conditional progression with a strain screen

Campaign: 17–18 November 2026. Four original flexible driving-lane sections: 16, 17, 18 and 22. The requested MnROAD Access files and existing LTPP FEM work were read; all new work is in this campaign directory.

## What was achieved

A runnable Q9 plane-strain FEM now links recorded MnROAD layer stacks, mixture E* and repeated-deformation summaries, dated ESAL exposure, weather proxies, retained permanent strain and a six-foot straightedge observation. It supplies date-dependent rut depth, transverse displacement, strain, stress diagnostics and saved volume states. The detailed derivation, earlier LTPP purpose, source audits and failures are in {link('the full method/diagnostic report',P/'REPORT.md')}.

**A fully qualified physical rutting model has not been established.** Two findings prevent that claim: the unconstrained calibration requires 24-44% permanent strain, and seven unloaded residual-stress refinement checks fail. Both are retained as failures.

The delivered bounded follow-up is a **retrospective, survey-anchored candidate**. Its later-survey RMSE is **{fe:.3f} mm**, versus **{persistence:.3f} mm** for persistence on the same 18 observations. The improvement is only {persistence-fe:.3f} mm on a small, correlated panel with unresolved measurement uncertainty. It is not strong evidence of added physical forecasting value or general new-road accuracy.

![Bounded anchored progression](evaluation_002/PROGRESSION.png)

## Why two versions are retained

The prior LTPP FEMs supplied mechanically constrained fields for numerical/PINN experiments and conditional rut predictions. Their negative forecasting and numerical results showed why elastic response, teacher imitation, scalar surface fitting and physical permanent behavior must be assessed separately. This campaign uses those lessons, adds linked MnROAD lab summaries, and keeps numerical/material/field claims separate. No PINN was trained.

`model_001` is the first, early-survey-calibrated, first-survey-anchored experiment. Its held-period RMSE is {old:.3f} mm, and its maximum saved integration-point permanent strains are approximately 24-44%. Those strains invalidate the small-strain physical interpretation. Matching some early rut observations does not repair that problem. Its original coefficients, prediction freeze, curves and states remain preserved.

`model_002` applies an explicit **5% maximum saved integration-point permanent-zz strain screen** over the declared exposure window. This is an engineering applicability screen, not a measured material yield/failure limit or a proof of continuous-field strain boundedness. The constrained least-squares coefficient is the smaller of the original optimum and the coefficient allowed by that screen. The screen is active in all four sections: the earlier observed growth cannot be reproduced under this reduced law while honoring that bound. The bounded case should therefore be read as a constrained anchored forecast, not a successful reconstruction of the whole earlier trajectory.

{table(caps)}

The bounded forecast and all controls start from the **last calibration survey**, in October 1996. Earlier observations determine the rate coefficients; the known origin observation supplies the forecast offset. The saved internal state is not reset at that origin. A measured scalar depth does not identify a full initial transverse profile or internal permanent state.

The cap depends on the declared future **exposure horizon**, which is known in this retrospective conditional exercise. It is not a universal identified material coefficient. Changing the requested horizon can change the screened coefficient; using it beyond the screened window is unsupported and the field-query command rejects that extrapolation. Future traffic/weather are treated as given historical forcing, not independently forecast. Source tests also postdate several field observations. No operational 1996 or prospectively blind forecast is claimed.

The strain-screened variant was added after detecting the first fit's kinematic failure. Its rule is recorded before its own scoring in `model_002/PROTOCOL_BEFORE_SCORING.json`. The original evaluation had already been launched, so this is a retrospective follow-up, even though later depth values are not read by the bounded runner and did not select the 5% screen. Both freeze files and the original failed result are retained.

## Paired later-survey errors

{table(met)}

{table(sections[sections.model=='FEM_bounded_last_anchor'][['section','n','MAE_mm','RMSE_mm','bias_mm']])}

All variants here use the same last-calibration observation as origin and the same held-period measurements. The unconstrained first-anchor and bounded last-anchor experiments have different origin rules; their error difference cannot be attributed solely to the strain cap.

The panel contains 32 earlier calibration surveys and 18 later evaluation surveys, with two fixed recorded stations per section. Surveys end before the first test pit/patch; minor crack sealing is disclosed. Four neighboring cells share traffic/climate, and station registration/measurement uncertainty remain. The small persistence error shows that much of the evaluation interval is a near-plateau; this limits the evidential value of a small further error reduction.

## Numerical and physical scope

All loaded fields driving the permanent-strain source, and all unloaded displacement/strain/surface/straightedge comparisons, meet the unchanged 2% contact/depth/domain checks. The worst progression-scope relative change is {100*scope['progression_max_relative']:.3f}%. Physical free-force/work checks, the independent half-space solution, uniform-eigenstrain and tensor patch tests, rigid-straightedge LP comparison, exposure-block tests, freeze/metric replay and fresh saved-state solves are retained.

**Full mechanical-field qualification remains failed:** seven unloaded residual-stress checks exceed 2%, up to {100*scope['max_required_relative']:.3f}%. Their failed decisions are not rewritten as passes. Those residual stresses are not used as inputs in this one-way progression law, but they also cannot be interpreted as qualified internal field mechanics or promoted as mechanical PINN teachers. Queried stresses are labeled diagnostic.

The one-way law accumulates vertical permanent strain from loaded elastic compression and a lab-informed repetition/temperature kernel. It is not a full tensor viscoplasticity/damage law. Effective 10 Hz E* is an elastic proxy; base modulus is assumed for three cells. Pressure/footprint, zero internal state at the first recorded traffic day, air temperature +10 C, and fixed 21.1 C unloading stiffness are explicit assumptions. The lab records contain assumed sample IDs/lab blends and sparse summary coefficients. The normalized temperature response is mostly extrapolated below repeated-deformation test temperatures. None of these assumptions is resolved by the low scalar error.

The source manifest and local dictionary document conversions. Recorded daily ESAL sums match all 50 selected surveys; missing traffic days mean zero recorded exposure, not established observed zero traffic. Approximately 7.2% of the full forcing-window exposure uses a temperature fill from calibration-period monthly weather averages. ESALs are used once, without an extra fourth-power multiplier.

## Files to use

- {link('Monthly bounded progression',M/'MONTHLY_PROGRESSION.csv')} and {link('paired predictions/observations',E/'PAIRED_PREDICTIONS.csv')}.
- {link('Bounded parameters',M/'PARAMETERS.csv')}, {link('verification',E/'VERIFICATION.json')}, {link('scoped numerical decision',P/'SCOPE_DECISION.json')}, and {link('failed full-field decision',P/'qualification_007/DECISION.json')}.
- {link('Field-query command',P/'query_fields.py')} defaults to the bounded candidate. {link('Example points',P/'example_points.csv')} and {link('example queried fields',E/'EXAMPLE_FIELDS.csv')} show the output format.
- `model_002/states/` contains last-calibration and last-evaluation FE nodes, connectivity, layer IDs, high/low displacements, permanent-strain integration-point states, source force and basis weights. Its temperature kernels link to the unchanged `model_001/kernels/`.
- {link('Reproduction instructions',P/'README.md')}, {link('input/progression protocol and scope amendment',P/'PROTOCOL.md')}, and {link('complete method and unconstrained failure',P/'REPORT.md')}.

The source databases and earlier LTPP work remain unchanged. This delivers a concrete conditional MnROAD progression experiment and its numerical/physical limits. It does not demonstrate accurate unanchored prediction on a new road or establish that all FEM approaches must fail. A stronger physical result requires a separately identified permanent-deformation law and initial state, better load/temperature/registration evidence, and independent field/internal validation.
'''
 (P/'RESULT.md').write_text(text)

if __name__=='__main__':main()
