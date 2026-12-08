"""Controlled FAA CC3 rutting pilot, reproducible from the existing local files.
Run from the thesis rutting root with Python 3 + numpy + xlrd. The project
already bundles xlrd: PYTHONPATH=ablation_study/outputs/external_integration/.runtime_deps python3 independent_rutting_checks_20261206/faa_cc3_audit.py
The structural proxy is not an FE calculation and the test is not a road holdout.
"""
from pathlib import Path
import json, math
import numpy as np
import xlrd

d = Path("01 - LTPP/NAPTF/source_files/CC3")
w = xlrd.open_workbook(d / "Rut-Depth.xls")
sources = {"FAA profiles/workbooks": "https://www.airporttech.tc.faa.gov/Airport-Pavement/Pavement-Test-Facilities/NAPTF-Construction-Cycles/Construction-Cycle-3/Profiler-Data-Rut-Depths-HMA", "FAA test sections": "https://www.airporttech.tc.faa.gov/Airport-Pavement/Pavement-Test-Facilities/NAPTF-Construction-Cycles/Construction-Cycle-3/Search-CC3-Database/Test-Items", "FAA traffic": "https://www.airporttech.tc.faa.gov/Airport-Pavement/Pavement-Test-Facilities/NAPTF-Construction-Cycles/Construction-Cycle-3/Search-CC3-Database/Traffic-Summary", "FAA trenching": "https://www.airporttech.tc.faa.gov/Airport-Pavement/Pavement-Test-Facilities/NAPTF-Construction-Cycles/Construction-Cycle-3/Post-Traffic-Testing/Trenching"}
out = {"sources": sources, "visits": {}, "pilot": {}, "trench_sensitivity": []}
rows = []
for z, s in zip([29, 37, 47, 56], w.sheets()[:4]):
    assert s.cell_value(0, 8) == 'Adjusted Rut Depth, inch'
    lane_visits = {}
    for gear, js in enumerate([(8, 9), (10, 11)]):
        pairs = []
        for i in range(2, s.nrows):
            r = s.row_values(i)
            if not all(isinstance(r[j], (float, int)) for j in [0,2,*js]):
                continue
            n = int(r[2])
            y = np.mean([r[j] for j in js]) * 25.4
            pairs.append((n, xlrd.xldate_as_datetime(r[0],w.datemode).date().isoformat()))
            if n in (24, 48, 66):
                rows.append((z,n,gear,y))
        assert len({x[0] for x in pairs}) == len(pairs), (s.name, gear, "duplicated exposure count")
        lane_visits["north_6wheel" if gear == 0 else "south_4wheel"] = {"visits":len(pairs),"first":pairs[0],"last":pairs[-1]}
    out["visits"][s.name] = lane_visits
assert len(rows) == 24
for epochs in [(24,48,66),(48,66),(66,)]:
    z,n,g,y = np.asarray([r for r in rows if r[1] in epochs]).T
    options = {}
    for mode in ("pass_gear", "fixed_inverse_square_depth", "learned_log_depth", "learned_linear_depth"):
        errors = []
        for u in np.unique(z):
            test = z == u
            train = ~test
            # Column for log(n) is zero when using only the 66-pass epoch.
            x = np.stack([np.ones_like(z),np.log(n / np.mean(epochs)),g],axis=1)
            fixed = 0*z
            if mode == "fixed_inverse_square_depth":
                fixed = 2*np.log(37/z)
            if mode == "learned_log_depth":
                x = np.column_stack([x,np.log(37/z)])
            if mode == "learned_linear_depth":
                x = np.column_stack([x,z-37])
            a = np.linalg.lstsq(x[train],(np.log(y)-fixed)[train],rcond=None)[0]
            pred = np.exp(x[test] @ a + fixed[test])
            errors.append(pred - y[test])
        err = np.asarray(errors)
        options[mode] = {"rmse_mm":float(np.sqrt(np.mean(err**2))),"mae_mm":float(np.mean(np.abs(err))),"fold_rmse_mm":np.sqrt(np.mean(err**2,axis=1)).tolist()}
    out["pilot"][','.join(map(str,epochs))] = options
for f in sorted(d.glob('Profiles*')):
    w = xlrd.open_workbook(f)
    for s in w.sheets()[:2]:
        p=np.array([r[:5] for r in (s.row_values(i) for i in range(4,s.nrows)) if all(isinstance(v,float) for v in r[:5])])
        p=p[np.argsort(p[:,0])]
        x=p[:,0]
        assert len(np.unique(x)) == len(x)
        for sign in [-1,1]:
            u=np.arange(13,17.01,.25)*sign
            for edge in (23,24,25):
                yy=np.stack([np.interp(u,x,c) for c in p[:,1:].T],axis=-1)
                crest=np.stack([np.interp([-edge,edge],x,c) for c in p[:,1:].T],axis=-1)
                chord=crest[0]+(crest[1]-crest[0])*(u[:,None]+edge)/(2*edge)
                dep=(chord-yy).mean(axis=0)*25.4
                out["trench_sensitivity"].append({"wall":s.name,"date":xlrd.xldate_as_datetime(s.cell_value(1,0),w.datemode).date().isoformat(),"positions":len(x),"side":sign,"edge_datum_ft":edge,"mean_interface_depression_mm":dep.tolist(),"asphalt_base_to_surface_ratio":dep[1]/dep[0],"median_endpoint_subbase_thickness_in":float(np.median(p[:,3]-p[:,4]))})
print(json.dumps(out, indent=2))
