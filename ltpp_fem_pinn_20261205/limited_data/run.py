"""Refit the frozen LTPP models on nested subsets of physical training sections."""
import contextlib
import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FRACTIONS = (1., .75, .50, .25, .10)
SUBSET_SEEDS = range(20261205, 20261215)


def main():
    train.torch.set_num_threads(1)
    train.torch.use_deterministic_algorithms(True)
    metrics, predictions, members = [], [], []
    for mode in ("anchored", "cold_start"):
        original = HERE.parent / "results" / mode
        data = pd.read_csv(original / "inputs.csv")
        is_training = data.evaluation_role.eq("training")
        sections = np.sort(data.loc[is_training, "physical_id"].unique())
        expected = pd.read_csv(original / "metrics.csv").query("role == 'section_holdout'")
        holdout_ids = data.loc[data.evaluation_role.eq("section_holdout"), "row_id"]
        for seed in SUBSET_SEEDS:
            order = np.random.default_rng(seed).permutation(sections)
            for fraction in FRACTIONS:
                if fraction == 1 and seed != SUBSET_SEEDS.start:
                    continue
                selected = order[:round(len(order) * fraction)]
                subset = data.loc[~is_training | data.physical_id.isin(selected)].copy()
                subset = subset.loc[~subset.evaluation_role.eq("training_site_later")]
                nrows = subset.evaluation_role.eq("training").sum()
                assert set(selected).isdisjoint(subset.loc[subset.evaluation_role.eq("section_holdout"), "physical_id"])
                assert set(selected).isdisjoint(subset.loc[subset.evaluation_role.eq("development"), "physical_id"])
                tags = dict(mode=mode, fraction=fraction, subset_seed=seed,
                            train_sections=len(selected), train_rows=nrows)
                with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                    out = Path(tmp) / "fit"
                    train.run(subset, out, mode)
                    score = pd.read_csv(out / "metrics.csv").query("role == 'section_holdout'")
                    held = pd.read_csv(out / "predictions.csv").query("evaluation_role == 'section_holdout'")
                for _, group in held.groupby("model"):
                    assert group.row_id.is_unique and set(group.row_id) == set(holdout_ids)
                error = held.prediction_mm - held.Y_mm
                recomputed = held.assign(sq=error**2).groupby(["model", "physical_id"]).sq.mean().groupby("model").mean() ** .5
                assert np.allclose(recomputed, score.set_index("model").rmse_mm.reindex(recomputed.index))
                if fraction == 1:
                    assert np.allclose(score.rmse_mm, expected.rmse_mm, atol=1e-6)
                metrics.append(score.assign(**tags))
                predictions.append(held.assign(**tags))
                members.append(pd.DataFrame({"physical_id": selected}).assign(**tags))
            print(mode, seed, "complete", flush=True)
    runs = pd.concat(metrics, ignore_index=True)
    runs.to_csv(HERE / "runs.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(HERE / "held_predictions.csv", index=False)
    pd.concat(members, ignore_index=True).to_csv(HERE / "training_sections.csv", index=False)
    summary = runs.groupby(["mode", "fraction", "train_sections", "model"]).rmse_mm.agg(
        ["mean", "std", "min", "max", "count"])
    summary.to_csv(HERE / "summary.csv")


if __name__ == "__main__":
    main()
