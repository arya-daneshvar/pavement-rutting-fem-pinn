"""Reproduce the Cell 235 interval audit and MnROAD release census."""
import io
import json
import subprocess
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
FEM = ROOT / "mnroad_cell235_fem_20261128"
DB = ROOT / "01 - LTPP/MnROAD_Complete_Data/MnROAD_Complete_Data_2026/MnROAD_2026.accdb 2"
RAW = ROOT / "mnroad_rutting_fem_20261117/raw"
LAB = {
    "dynamic_modulus": "MAT_HMA_DYNAMIC_MODULUS_TST_MV",
    "repeated_permanent": "MAT_HMA_REPEATED_PERM_DEFRM_MV",
    "triaxial_creep": "MAT_HMA_TRIAXIAL_STATIC_CREEP_MV",
    "flow_number": "MAT_HMA_FLOW_NUMBER_TEST_MV",
    "aggregate_resilient_modulus": "MAT_AGG_RESILIENT_MODULUS_MV",
}
ACCESS_DATE = "%m/%d/%y %H:%M:%S"

sys.path.insert(0, str(FEM))
from data import DEFAULT_DATA, remove_datum, rut_operator, scans, sheet


def release(name):
    return pd.read_csv(RAW / f"{name}.csv", low_memory=False)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def counts(source, dates):
    return source.groupby("date").passes.sum(min_count=1).reindex(dates)


def audit_cell235():
    traffic = sheet(DEFAULT_DATA, "Traffic Data 2017-2020")
    inside = traffic.loc[traffic.LANE.eq("Inside")].copy()
    inside = inside.rename(columns={"DATE_OF_TEST": "date", "COUNT_TRUCKS": "passes"})
    archive = release("TRAFFIC_MV")
    archive = archive.loc[
        archive.ROADWAY_NAME.eq("MnROAD Low Volume Road") & archive.LANE.eq("Inside")
    ].rename(columns={"TRUCK_TOTAL": "passes"}).copy()
    archive["date"] = pd.to_datetime(archive.DAY, format=ACCESS_DATE)

    temperature = pd.concat(
        [sheet(DEFAULT_DATA, f"Pavement Temp {year}") for year in range(2017, 2021)],
        ignore_index=True,
    )
    channel_names = [f"SEQ_{i}" for i in range(1, 13)]
    # Use the same plausibility range as the existing replay. These are counts
    # of available samples and do not certify sensor calibration.
    for channel in channel_names:
        values = pd.to_numeric(temperature[channel], errors="coerce")
        temperature[channel] = values.where(values.between(-40, 75))
    clock = ["DAY", "HOUR", "QHR"]
    assert not temperature.duplicated(clock).any(), "Temperature timestamps must be unique"
    assert temperature.HOUR.between(0, 23).all() and temperature.QHR.between(0, 3).all()
    temperatures_per_day = temperature.groupby("DAY")[channel_names].count()
    near_surface_available = (
        temperature.loc[temperature.HOUR.between(7, 16)]
        .groupby("DAY")[["SEQ_2", "SEQ_3"]].count().sum(axis=1).gt(0)
    )

    scan_table, profiles = scans(DEFAULT_DATA)
    dates = sorted({key[0] for key in profiles if key[1] == "Inside"})
    timeline = release("SECTION_TIMELINE_MV")
    construction = pd.to_datetime(
        timeline.loc[
            timeline.SECTION_ID.eq("235-I-2017") & timeline.EVENT_DESCRIPTION.eq("Section Constructed"),
            "EVENT_DATE",
        ].item(), format=ACCESS_DATE,
    )
    calendar = pd.date_range(construction, dates[-1], inclusive="left", name="date")
    daily = pd.DataFrame({
        "workbook_passes": counts(inside, calendar),
        "workbook_passes_exact_row_dedup": counts(inside.drop_duplicates(), calendar),
        "archive_passes": counts(archive, calendar),
        "replay_proxy_temperature_present": near_surface_available.reindex(calendar, fill_value=False),
    })
    daily = daily.join(temperatures_per_day.reindex(calendar, fill_value=0).fillna(0).astype(int))
    daily.to_csv(OUT / "cell235_daily.csv")

    repeated = []
    for (date, lane, station), group in scan_table.loc[scan_table.scan.gt(0)].groupby(
        ["day", "lane", "station"]
    ):
        for first, second in combinations(group.scan, 2):
            a, b = [profiles[date, lane, station, scan] for scan in (first, second)]
            change = rut_operator(b) - rut_operator(a)
            repeated.append({
                "date": date.date().isoformat(), "lane": lane, "station_ft": int(station),
                "profile_rms_mm": rms(remove_datum(b - a)),
                "inner_delta_mm": float(change[0]), "outer_delta_mm": float(change[1]),
            })

    intervals = []
    for start, end in zip([construction, *dates[:-1]], dates):
        exposures = daily.loc[(daily.index >= start) & (daily.index < end)]
        a = {key[2]: value for key, value in profiles.items() if key[:2] == (start, "Inside") and key[3] == 1}
        b = {key[2]: value for key, value in profiles.items() if key[:2] == (end, "Inside") and key[3] == 1}
        paired = sorted(a.keys() & b.keys())
        profile_changes = np.array([remove_datum(b[station] - a[station]) for station in paired])
        rut_changes = np.array([rut_operator(b[station]) - rut_operator(a[station]) for station in paired])
        row = {
            "start": start.date(), "end_excluded": end.date(), "calendar_days": len(exposures),
            "days_with_logged_count": int(exposures.workbook_passes.notna().sum()),
            "days_without_logged_count": int(exposures.workbook_passes.isna().sum()),
            "days_with_explicit_zero": int(exposures.workbook_passes.eq(0).sum()),
            "workbook_pass_sum": int(exposures.workbook_passes.sum()),
            "workbook_pass_sum_exact_row_dedup": int(exposures.workbook_passes_exact_row_dedup.sum()),
            "archive_pass_sum": int(exposures.archive_passes.sum()),
            "days_missing_replay_temperature_proxy": int((~exposures.replay_proxy_temperature_present).sum()),
            "days_with_all_12_channels_96_samples": int(exposures[channel_names].eq(96).all(axis=1).sum()),
            "paired_inside_stations": len(paired),
            "registered_profile_change_rms_mm": rms(profile_changes) if paired else None,
            "wheelpath_rut_change_rms_mm": rms(rut_changes) if paired else None,
            "wheelpath_rut_change_mean_mm": float(rut_changes.mean()) if paired else None,
            "wheelpaths_with_signed_decrease": int((rut_changes < 0).sum()),
        }
        intervals.append(row)
    pd.DataFrame(intervals).to_csv(OUT / "cell235_intervals.csv", index=False)
    pd.DataFrame(repeated).to_csv(OUT / "cell235_same_day_repeats.csv", index=False)

    start = pd.Timestamp("2017-08-18")  # start used by the archived replay
    replay_days = daily.loc[start:]
    duplicate_days = inside.loc[inside.date.isin(replay_days.index) & inside.date.duplicated(keep=False)]
    duplicate_counts = {
        str(date.date()): [int(value) for value in group.passes]
        for date, group in duplicate_days.groupby("date")
    }
    sensors = sheet(DEFAULT_DATA, "Sensor Locations")
    return {
        "first_inside_alps": dates[0].date().isoformat(),
        "inside_dates": len(dates),
        "inside_profiles": sum(key[1] == "Inside" for key in profiles),
        "same_day_repeat_pairs": len(repeated),
        "replay_period_days": len(replay_days),
        "replay_period_days_logged": int(replay_days.workbook_passes.notna().sum()),
        "replay_period_days_without_count": int(replay_days.workbook_passes.isna().sum()),
        "replay_period_days_with_zero_count": int(replay_days.workbook_passes.eq(0).sum()),
        "replay_workbook_pass_sum": int(replay_days.workbook_passes.sum()),
        "replay_archive_pass_sum": int(replay_days.archive_passes.sum()),
        "replay_days_workbook_archive_disagree": int(
            (~replay_days.workbook_passes.fillna(-1).eq(replay_days.archive_passes.fillna(-1))).sum()
        ),
        "replay_workbook_exact_row_dedup_pass_sum": int(replay_days.workbook_passes_exact_row_dedup.sum()),
        "replay_dates_with_multiple_count_rows": duplicate_counts,
        "routine_speed_field_values": sorted(int(x) for x in inside.SPEED_AVG.dropna().unique()),
        "temperature_workbook_depths_in": {
            str(int(row.SENSOR_SEQ)): float(row.SENSOR_DEPTH_IN)
            for row in sensors.loc[sensors.MODEL_LETTERS.eq("TC")].itertuples()
            if f"SEQ_{int(row.SENSOR_SEQ)}" in channel_names
        },
        "temperature_sensor_lane_section_ids": sorted(
            sensors.loc[sensors.MODEL_LETTERS.eq("TC"), "SECTION_ID"].unique()
        ),
        "replay_temperature_samples_by_depth_channel": {
            name: int(replay_days[name].sum()) for name in channel_names
        },
        "replay_expected_temperature_samples_per_channel": int(len(replay_days) * 96),
        "inside_dynamic_type_counts": sensors.loc[sensors.DYNAMIC_STATIC.eq("D")].MODEL_LETTERS.value_counts().to_dict(),
    }


def census():
    tables = subprocess.check_output(["mdb-tables", "-1", str(DB)], text=True).splitlines()
    sensors = pd.read_csv(io.BytesIO(subprocess.check_output(["mdb-export", str(DB), "SENSORS_MV"])))
    sections = release("SECTIONS_MV")
    eligible = sections.loc[
        sections.ROADWAY_NAME.str.startswith("MnROAD Low Volume Road", na=False)
        & sections.SECTION_ID.str.contains(r"-I-\d{4}$", na=False)
        & sections.LANE_SURFACE.eq("Flexible")
    ].copy()
    eligible = eligible.set_index("SECTION_ID")
    assert eligible.index.is_unique
    result = eligible[["CELL", "SECTION_START_DATE", "SECTION_END_DATE", "STUDY_NAME"]].copy()
    alps_visits = release("FIELD_RUTTING_ALPS_MV").groupby("SECTION_ID").DAY.nunique()
    result["alps_processed_dates"] = alps_visits.reindex(result.index, fill_value=0)
    selected_sensors = {
        "strain": sensors.DATA_TYPE.eq("Dynamic") & sensors.SENSOR_TYPE.eq("Strain"),
        "soil_pressure": sensors.MODEL_LETTERS.isin(["PG", "PH", "PK"]),
        "displacement_or_reference": sensors.SENSOR_TYPE.eq("Displacement"),
        "soil_water_content": sensors.MODEL_LETTERS.isin(["EW", "ME", "MG", "MS", "NP", "RE", "TD"]),
        "temperature": sensors.MODEL_LETTERS.eq("TC"),
    }
    for field, selected in selected_sensors.items():
        group = sensors.loc[selected].groupby("SECTION_ID")
        result[f"{field}_ids"] = group.SENSOR_ID.nunique().reindex(result.index, fill_value=0)
        result[f"{field}_depth_count"] = group.SENSOR_DEPTH_IN.nunique().reindex(result.index, fill_value=0)
    for field, table in LAB.items():
        result[f"{field}_rows"] = release(table).groupby("SECTION_ID").size().reindex(result.index, fill_value=0)
    result.to_csv(OUT / "mnroad_lvr_catalog.csv")

    survey = result.alps_processed_dates.ge(3)
    response = result.strain_ids.gt(0) & result.soil_pressure_ids.gt(0)
    permanent = result[["repeated_permanent_rows", "triaxial_creep_rows", "flow_number_rows"]].sum(axis=1).gt(0)
    deeper = result.soil_water_content_depth_count.ge(2)
    references = result.displacement_or_reference_ids.gt(0)
    return {
        "flexible_inside_section_versions": len(result),
        "sections_with_at_least_three_processed_alps_dates": int(survey.sum()),
        "sections_with_strain_and_soil_pressure_catalog_ids": int(response.sum()),
        "sections_with_both_and_at_least_three_processed_alps_dates": result.index[survey & response].tolist(),
        "also_with_multi_depth_water_content_catalog_ids": result.index[survey & response & deeper].tolist(),
        "also_with_any_displacement_or_reference_catalog_id": result.index[survey & response & references].tolist(),
        "also_with_any_matched_section_permanent_lab_summary": result.index[survey & response & permanent].tolist(),
        "sensor_value_tables_for_screened_types": [
            table for table in tables
            if table.startswith(("TC_VALUES", "PG_VALUES", "LE_VALUES", "TE_VALUES", "TD_VALUES", "EW_VALUES"))
        ]
    }


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="Workbook contains no default style")
    audit = {"cell235": audit_cell235(), "local_mnroad_release": census()}
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
