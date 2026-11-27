"""The separate panels of 05 (`<fit>/figures/separate_panels/`): one slide-sized figure per test.
So far the correlations between components (plot_stats.figures.plot_component_pair) and the
primary and clinical variables (plot_categorical_effect, plot_numerical_effect)."""

import numpy as np
import pandas as pd
import pytest
from gMRItensor.subject_statistics import primary_effects
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.patches import PathPatch
from plot_stats.components import component_correlations
from plot_stats.data import (
    adjusted_coefficients,
    first_variable_texts,
    levels,
    pair_residuals,
    parse_categories,
    term_residuals,
)
from plot_stats.figures import (
    CATEGORY_COLOR,
    CATEGORY_PANEL_SIZE,
    GROUP_FILL_ALPHA,
    PANEL_SIZE,
    p_perm_text,
    plot_categorical_effect,
    plot_component_pair,
    plot_numerical_effect,
    subject_styles,
)

PRIMARY_CATEGORICAL = ["Group", "Sex"]


def subjects() -> pd.DataFrame:
    """92 subjects; c2 follows c1 beyond Group and Age, c3 is independent of both; one subject
    without an Age, who is in no test."""
    rng = np.random.default_rng(1)
    group = np.array(["REF"] * 49 + ["iNPH"] * 43)
    age = np.where(group == "REF", rng.normal(58, 10, 92), rng.normal(74, 6, 92))
    shared = 0.3 * (group == "iNPH") + 0.01 * (age - 65)
    c1 = 1 + shared + rng.normal(0, 0.2, 92)
    frame = pd.DataFrame(
        {
            "subjects": [f"S{i:03d}" for i in range(92)],
            "Group": group,
            "Sex": rng.choice(["F", "M"], 92),
            "Age": age,
            "c1": c1,
            "c2": 1 - shared + 0.8 * c1 + rng.normal(0, 0.1, 92),
            "c3": 1 + rng.normal(0, 0.2, 92),
        },
    )
    frame.loc[5, "Age"] = np.nan
    return frame


@pytest.fixture(scope="module")
def pairs() -> pd.DataFrame:
    return component_correlations(
        subjects(),
        PRIMARY_CATEGORICAL,
        ["Age"],
        n_permutations=99,
    )


def test_the_adjusted_coefficients_correlate_as_the_tested_partial_r(
    pairs: pd.DataFrame,
) -> None:
    frame = subjects()
    for _, pair in pairs.iterrows():
        points = pair_residuals(frame, pair, PRIMARY_CATEGORICAL)
        assert len(points) == pair["n"] == 91
        r = np.corrcoef(points["x"], points["y"])[0, 1]
        assert r == pytest.approx(pair["partial_r"])


def pair_figure(
    pairs: pd.DataFrame,
    a: int,
    b: int,
    marker_variable: str | None = "Sex",
) -> tuple[Figure, pd.Series]:
    styled, palette, shapes = subject_styles(subjects(), "Group", marker_variable)
    pair = pairs[(pairs["component_a"] == a) & (pairs["component_b"] == b)].iloc[0]
    points = pair_residuals(styled, pair, PRIMARY_CATEGORICAL)
    return plot_component_pair(points, pair, palette, shapes), pair


def legend_texts(fig: Figure) -> list[list[str]]:
    return [
        [t.get_text() for t in legend.get_texts()] for legend in fig.findobj(Legend)
    ]


def test_a_pair_is_one_slide_sized_panel_without_a_title(pairs: pd.DataFrame) -> None:
    fig, _ = pair_figure(pairs, 1, 2)
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    assert tuple(fig.get_size_inches()) == pytest.approx(PANEL_SIZE)
    assert [ax.get_title(loc=loc) for loc in ("left", "center", "right")] == [
        "",
        "",
        "",
    ]
    assert fig.get_suptitle() == ""
    assert ax.get_xlabel() == "Component 1, adjusted (a.u.)"
    assert ax.get_ylabel() == "Component 2, adjusted (a.u.)"


def test_the_line_is_the_fit_of_the_adjusted_coefficients(pairs: pd.DataFrame) -> None:
    fig, pair = pair_figure(pairs, 1, 2)
    points = pair_residuals(subjects(), pair, PRIMARY_CATEGORICAL)
    x, y = points["x"].to_numpy(), points["y"].to_numpy()
    (line,) = [line for line in fig.axes[0].get_lines() if line.get_label()[:1] == "$"]
    xs, ys = line.get_data()
    assert np.diff(ys) / np.diff(xs) == pytest.approx(x @ y / (x @ x))


def test_the_line_legend_gives_R_and_p_perm_and_the_other_the_groups(
    pairs: pd.DataFrame,
) -> None:
    fig, pair = pair_figure(pairs, 1, 3)
    texts = legend_texts(fig)
    assert [f"$R = {pair['partial_r']:.2f}$\n{p_perm_text(pair['p_perm'])}"] in texts
    frame = subjects()
    assert [*levels(frame["Group"]), *levels(frame["Sex"])] in texts


def test_without_a_marker_variable_the_legend_names_only_the_groups(
    pairs: pd.DataFrame,
) -> None:
    fig, _ = pair_figure(pairs, 1, 3, marker_variable=None)
    assert levels(subjects()["Group"]) in legend_texts(fig)


PRIMARY = ["Group", "Sex", "Age"]


@pytest.fixture(scope="module")
def primary() -> pd.DataFrame:
    frame = subjects()
    coefficients = frame[["c1", "c2", "c3"]].to_numpy()
    return primary_effects(
        coefficients,
        frame,
        PRIMARY,
        PRIMARY_CATEGORICAL,
        n_permutations=99,
    )


def primary_row(primary: pd.DataFrame, term: str, component: int) -> pd.Series:
    return primary[
        (primary["term"] == term) & (primary["component"] == component)
    ].iloc[0]


def test_the_adjusted_group_means_differ_by_the_tested_estimate(
    primary: pd.DataFrame,
) -> None:
    frame = subjects()
    for term in PRIMARY_CATEGORICAL:
        for component in (1, 2, 3):
            row = primary_row(primary, term, component)
            level, reference = row["level"].split(" vs ")  # gmri's "iNPH vs REF"
            points = adjusted_coefficients(frame, row, PRIMARY_CATEGORICAL)
            assert len(points) == row["n"] == 91
            means = points.groupby(points[term].astype(str))["y"].mean()
            assert means[level] - means[reference] == pytest.approx(row["estimate"])


def test_the_adjusted_age_correlates_as_the_tested_partial_r(
    primary: pd.DataFrame,
) -> None:
    frame = subjects()
    for component in (1, 2, 3):
        row = primary_row(primary, "Age", component)
        points = term_residuals(frame, row, PRIMARY_CATEGORICAL)
        assert len(points) == row["n"] == 91
        r = np.corrcoef(points["x"], points["y"])[0, 1]
        assert r == pytest.approx(row["partial_r"])


def categorical_figure(
    primary: pd.DataFrame,
    term: str,
    component: int,
) -> tuple[Figure, pd.Series]:
    styled, palette, shapes = subject_styles(subjects(), "Group", "Sex")
    row = primary_row(primary, term, component)
    points = adjusted_coefficients(styled, row, PRIMARY_CATEGORICAL)
    box_colors = palette if term == "Group" else None
    figure = plot_categorical_effect(
        points, row, levels(styled[term]), box_colors, palette, shapes,
    )  # fmt: skip
    return figure, row


def test_a_categorical_variable_is_a_box_per_level_with_the_bracket_of_its_p_perm(
    primary: pd.DataFrame,
) -> None:
    fig, row = categorical_figure(primary, "Group", 1)
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    assert tuple(fig.get_size_inches()) == pytest.approx(CATEGORY_PANEL_SIZE)
    assert [ax.get_title(loc=loc) for loc in ("left", "center", "right")] == [
        "",
        "",
        "",
    ]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("", "Component 1, adjusted (a.u.)")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["REF", "iNPH"]
    assert [t.get_text() for t in ax.texts] == [p_perm_text(row["p_perm"])]
    assert [*levels(subjects()["Group"]), *levels(subjects()["Sex"])] in legend_texts(
        fig,
    )


def box_colors(fig: Figure) -> list[tuple[float, ...]]:
    return [p.get_facecolor() for p in fig.axes[0].patches if isinstance(p, PathPatch)]


def test_only_the_group_variable_has_boxes_in_the_group_colours(
    primary: pd.DataFrame,
) -> None:
    _, palette, _ = subject_styles(subjects(), "Group", "Sex")
    group, _ = categorical_figure(primary, "Group", 2)
    expected = [to_rgba(palette[level], GROUP_FILL_ALPHA) for level in ("REF", "iNPH")]
    np.testing.assert_allclose(box_colors(group), expected)
    sex, _ = categorical_figure(primary, "Sex", 2)
    np.testing.assert_allclose(box_colors(sex), [to_rgba(CATEGORY_COLOR)] * 2)


def test_a_numerical_variable_is_drawn_as_a_pair_of_components(
    primary: pd.DataFrame,
) -> None:
    styled, palette, shapes = subject_styles(subjects(), "Group", "Sex")
    row = primary_row(primary, "Age", 3)
    points = term_residuals(styled, row, PRIMARY_CATEGORICAL)
    fig = plot_numerical_effect(points, row, palette, shapes, "Age, adjusted (years)")
    ax = fig.axes[0]
    assert tuple(fig.get_size_inches()) == pytest.approx(PANEL_SIZE)
    assert (ax.get_xlabel(), ax.get_ylabel()) == (
        "Age, adjusted (years)",
        "Component 3, adjusted (a.u.)",
    )
    assert [
        f"$R = {row['partial_r']:.2f}$\n{p_perm_text(row['p_perm'])}",
    ] in legend_texts(fig)
    assert [*levels(styled["Group"]), *levels(styled["Sex"])] in legend_texts(fig)


def test_a_clinical_variable_is_labelled_as_the_first_set_gives_it() -> None:
    _, first, _ = parse_categories(
        "Volume=ventricles_volume_ml[mL,Ventricles];Body=Height[cm]",
    )
    _, second, _ = parse_categories(
        "A=ventricles_volume_ml[ml,Ventricular volume],Weight[kg,Body weight]",
    )
    units, names = first_variable_texts([first, second])
    assert units == {"ventricles_volume_ml": "mL", "Height": "cm", "Weight": "kg"}
    assert names == {"ventricles_volume_ml": "Ventricles", "Weight": "Body weight"}
