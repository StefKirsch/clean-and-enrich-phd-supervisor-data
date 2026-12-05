from __future__ import annotations
import ast
from textwrap import fill

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.ticker import MaxNLocator


def _as_bool(value) -> bool:
    """Interpret CSV flags without treating the string 'False' as truthy."""
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "1.0"}
    return pd.notna(value) and bool(value)


def _as_list(value) -> list:
    """Restore collections written by DataFrame.to_csv using safe literal parsing."""
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return [value]
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return list(value)
    return [] if pd.isna(value) else [value]


def _normalize_plot_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Give native extraction rows and CSV-loaded rows the same chart input types."""
    result = df.copy()
    for column in ("phd_match_by", "phd_decision_reason", "processing_error", "phd_orcid",
                   "contributor_lookup_method", "sup_match_by", "contributor_name_narcis"):
        if column in result:
            result[column] = result[column].fillna("").astype(str).str.strip()
    if "phd_id" in result:
        result["phd_id"] = result["phd_id"].replace(r"^\s*$", None, regex=True)
    for column in ("affiliation_match", "near_exact_match", "exact_match", "contributor_confirmed"):
        if column in result:
            result[column] = result[column].map(_as_bool).astype(bool)
    for column in ("name_matches_open_alex", "contributor_name", "contributor_id", "contributor_orcid"):
        if column in result:
            result[column] = result[column].map(_as_list)
    for column in ("n_shared_pubs", "n_shared_inst_grad"):
        if column in result:
            result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0)
    if "n_close_matches" in result:
        result["n_close_matches"] = pd.to_numeric(result["n_close_matches"], errors="coerce")
    return result


def plot_confirmation_stacks(
    unconfirmed: pd.Series,
    confirmed: pd.Series,
    *,
    ylabel: str,
    color_confirmed: str,
) -> plt.Axes:
    """Plot two count stacks with labels beside the nonzero segments in index order."""
    counts_by_status = [counts[counts.gt(0)] for counts in (unconfirmed, confirmed)]
    labels_by_status = [
        [fill(category, width=34, break_long_words=False, break_on_hyphens=False) for category in counts.index]
        for counts in counts_by_status
    ]
    font_size = 8.5
    line_height = 1.25 * font_size
    label_gap = 3
    label_heights = [
        np.array([label.count("\n") + 1 for label in labels]) * line_height
        for labels in labels_by_status
    ]
    bottom_margin, top_margin = 0.19, 0.87
    required_points = max(sum(heights) + label_gap * len(heights) for heights in label_heights)
    figure_height = max(4.1, (required_points + 12) / (72 * (top_margin - bottom_margin)))
    figure, ax = plt.subplots(figsize=(8.5, figure_height))
    figure.subplots_adjust(left=0.10, right=0.99, bottom=bottom_margin, top=top_margin)
    totals = [int(counts.sum()) for counts in counts_by_status]
    upper = max(1, max(totals) * 1.06)
    units_per_point = upper / (72 * figure_height * (top_margin - bottom_margin))
    bar_width = 0.16
    ax.set(xlim=(-0.18, 1.88), ylim=(0, upper), ylabel=ylabel)
    ax.set_xticks([0, 1], [f"Unconfirmed ({totals[0]:,})", f"Confirmed ({totals[1]:,})"])
    ax.tick_params(axis="x", length=0, labelsize=9, pad=6)
    ax.tick_params(axis="y", labelsize=8, length=3)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.spines[["right", "top"]].set_visible(False)

    for x, (counts, labels, heights, color) in enumerate(zip(
        counts_by_status, labels_by_status, label_heights, ("tab:red", color_confirmed),
    )):
        bottoms = counts.cumsum() - counts
        base_color = np.array(to_rgb(color))
        lighter_color = 0.62 * base_color + 0.38
        ax.bar(x, counts, bottom=bottoms, width=bar_width,
               color=[(base_color, lighter_color)[i % 2] for i in range(len(counts))])

        centers = (bottoms + counts / 2).to_numpy()
        half_heights = heights * units_per_point / 2
        gap = label_gap * units_per_point
        # Spread crowded labels in segment order, then bring them inside the upper edge.
        positions = []
        edge = gap
        for center, half_height in zip(centers, half_heights):
            position = max(center, edge + half_height)
            positions.append(position)
            edge = position + half_height + gap
        edge = upper - gap
        for index in reversed(range(len(positions))):
            positions[index] = min(positions[index], edge - half_heights[index])
            edge = positions[index] - half_heights[index] - gap

        for center, position, label, count in zip(centers, positions, labels, counts):
            ax.plot([x + bar_width / 2, x + 0.11, x + 0.15, x + 0.17],
                    [center, center, position, position], color="0.45", linewidth=0.65)
            ax.text(x + 0.245, position, f"{count:,}", fontsize=font_size, ha="right", va="center")
            ax.text(x + 0.27, position, label, fontsize=font_size, va="center", linespacing=1.15)

    return ax


class PhDMatchPlotter:
    """
    Encapsulates the data wrangling and plotting logic for the
    PhD-matching confirmation chart.

    Parameters
    ----------
    df : pd.DataFrame
        Raw extraction frame containing at least the columns listed
        in `_REQUIRED_COLS`.
    intra_gap : float, default 0.6
        Horizontal distance between adjacent bar centers.
    bar_width : float, default 0.5
        Thickness of each bar.
    color_confirmed : str, default "tab:blue"
        Face color for confirmed bars.
    color_not_confirmed : str, default "tab:red"
        Face color for not-confirmed bars.
    """

    _REQUIRED_COLS: tuple[str, ...] = (
        "phd_name", "phd_id", "phd_match_by", "phd_match_score",
        "affiliation_match", "near_exact_match", "exact_match"
    )

    _UNCONFIRMED_REASONS = {
        "Missing or invalid thesis year": "Matching skipped because the thesis year was missing or invalid",
        "No supported author candidate": "No supported OpenAlex author candidate",
        "No independent confirmation":
            "OpenAlex name match lacked enough thesis title, affiliation or coauthorship evidence",
        "Ambiguous title or name evidence": "Ambiguous title or name evidence",
        "Conflicting thesis authorship": "Conflicting thesis authorship evidence",
    }
    _CONFIRMED_METHODS = {
        "repository_doi":
            "OpenAlex dissertation matched the thesis DOI and listed one author matching the thesis creator",
        "repository_orcid": "Thesis creator ORCID matched to an OpenAlex author",
        "coauthorship": "Dated coauthorship on at least two works with listed contributors",
    }
    _RANKING_CATEGORIES = {
        ("fuzzy", False): "Fuzzy title match only",
        ("fuzzy", True): "Fuzzy title match and thesis institution affiliation",
        ("near-exact", False): "Near-exact title match only",
        ("near-exact", True): "Near-exact title match and thesis institution affiliation",
        ("exact", False): "Exact title match only",
        ("exact", True): "Exact title match and thesis institution affiliation",
    }
    _INTERRUPTED = "PhD matching interrupted by an OpenAlex request error"
    _NO_CANDIDATE = "No OpenAlex author candidate recorded"
    _UNCONFIRMED = "OpenAlex author candidate found without a recorded confirmation reason"
    _AFFILIATION_ONLY = "Thesis institution affiliation only"
    _AFFILIATION_UNSPECIFIED_TITLE = "Thesis institution affiliation with title evidence unrecorded"
    _OTHER_CONFIRMED = "PhD confirmed with other or unrecorded evidence"
    _UNCONFIRMED_CATEGORIES = [*_UNCONFIRMED_REASONS.values(), _INTERRUPTED, _NO_CANDIDATE, _UNCONFIRMED]
    _BAR_CATEGORIES = [
        *_UNCONFIRMED_CATEGORIES,
        _AFFILIATION_ONLY, _AFFILIATION_UNSPECIFIED_TITLE, *_RANKING_CATEGORIES.values(),
        *_CONFIRMED_METHODS.values(), _OTHER_CONFIRMED,
    ]
    CONFIRMATION_STACK_ORDER = [
        _UNCONFIRMED_REASONS["Missing or invalid thesis year"],
        _INTERRUPTED,
        _UNCONFIRMED_REASONS["Conflicting thesis authorship"],
        _UNCONFIRMED_REASONS["No supported author candidate"],
        _NO_CANDIDATE,
        _UNCONFIRMED_REASONS["No independent confirmation"],
        _UNCONFIRMED_REASONS["Ambiguous title or name evidence"],
        _UNCONFIRMED,
        *_CONFIRMED_METHODS.values(), *_RANKING_CATEGORIES.values(),
        _AFFILIATION_ONLY, _AFFILIATION_UNSPECIFIED_TITLE, _OTHER_CONFIRMED,
    ]

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        intra_gap: float = 0.6,
        bar_width: float = 0.5,
        color_confirmed: str = "tab:blue",
        color_not_confirmed: str = "tab:red",
    ) -> None:
        if not set(self._REQUIRED_COLS).issubset(df.columns):
            missing = set(self._REQUIRED_COLS) - set(df.columns)
            raise ValueError(f"DataFrame missing columns: {missing}")

        self.df = _normalize_plot_frame(df)
        self.intra_gap = intra_gap
        self.bar_width = bar_width
        self.color_confirmed = color_confirmed
        self.color_not_confirmed = color_not_confirmed

        self._prepare()

    # -----------------------------------------------------------------
    # public helpers
    # -----------------------------------------------------------------
    @property
    def n_phds(self) -> int:
        return len(self.df_unique)

    @property
    def n_confirmed(self) -> int:
        return self.df_unique["phd_match_by"].ne("").sum()

    def plot(self, *, ax: plt.Axes | None = None) -> plt.Axes:
        """Render the bar chart; return the `Axes` used."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 8))
        else:
            fig = ax.figure

        bars = ax.bar(
            self.x_pos,
            self.match_counts.values,
            width=self.bar_width,
            color=self.colors,
            edgecolor="black",
        )
        ax.bar_label(bars, label_type="edge")

        # ticks / labels
        ax.set_xticks(self.x_pos, self._BAR_CATEGORIES, rotation=90)
        ax.set_ylabel("Number of PhDs")
        ax.set_xlabel("Match Category")
        ax.set_title(
            f"Confirmed {self.n_confirmed} out of {self.n_phds} PhDs", fontsize=10
        )
        fig.suptitle("PhD Matching Confirmation by Category", fontsize=12)

        # legend
        ax.legend(
            handles=[
                plt.Line2D([], [], marker="s", linestyle="", color=self.color_not_confirmed,
                           label="Not confirmed"),
                plt.Line2D([], [], marker="s", linestyle="", color=self.color_confirmed,
                           label="Confirmed"),
            ],
            loc="upper left",
        )

        fig.tight_layout()
        return ax

    # -----------------------------------------------------------------
    # internal helpers
    # -----------------------------------------------------------------
    def _prepare(self) -> None:
        
        phd_key = ["integer_id"] if "integer_id" in self.df else ["phd_name", "phd_id"]
        self.df_unique = self.df.drop_duplicates(subset=phd_key).copy()
        self.df_unique["match_category"] = pd.Series(
            [self._determine_category_row(row) for _, row in self.df_unique.iterrows()],
            index=self.df_unique.index, dtype=object,
        )

        # counts & colors
        self.match_counts = (
            self.df_unique["match_category"]
            .value_counts()
            .reindex(self._BAR_CATEGORIES, fill_value=0)
        )
        self.colors = [
            self.color_not_confirmed if category in self._UNCONFIRMED_CATEGORIES else self.color_confirmed
            for category in self._BAR_CATEGORIES
        ]
        self.x_pos = np.arange(len(self._BAR_CATEGORIES)) * self.intra_gap

    def _determine_category_row(self, row: pd.Series) -> str:
        method = row["phd_match_by"]
        if not method:
            reason = row.get("phd_decision_reason")
            if reason in self._UNCONFIRMED_REASONS:
                return self._UNCONFIRMED_REASONS[reason]
            if row.get("processing_error"):
                return self._INTERRUPTED
            if pd.isna(row["phd_id"]) and not row.get("phd_orcid"):
                return self._NO_CANDIDATE
            return self._UNCONFIRMED
        if method != "ranking":
            return self._CONFIRMED_METHODS.get(method, self._OTHER_CONFIRMED)

        affiliation = row["affiliation_match"]
        if row["exact_match"]:
            return self._RANKING_CATEGORIES["exact", affiliation]
        if row["near_exact_match"]:
            return self._RANKING_CATEGORIES["near-exact", affiliation]
        if affiliation:
            close_titles = row.get("n_close_matches")
            if pd.isna(close_titles):
                return self._AFFILIATION_UNSPECIFIED_TITLE
            if close_titles == 0:
                return self._AFFILIATION_ONLY
        return self._RANKING_CATEGORIES["fuzzy", affiliation]


# ---------------------------------------------------------------------
# USAGE
# ---------------------------------------------------------------------
# plotter = PhDMatchPlotter(extraction_df)
# ax = plotter.plot()
# plt.show()


class ContributorMatchPlotter:
    """
    Encapsulates the data wrangling and plotting logic for the
    contributor-matching confirmation chart, including extraction rows with
    no listed contributor.

    Categories use the exported lookup route and confirmation evidence.
    Counts and colors use the exported ``contributor_confirmed`` decision.

    Parameters
    ----------
    df : pd.DataFrame
        Extraction frame; must contain the columns listed in
        `_REQUIRED_COLS`. PhDs are grouped by source `integer_id` when
        available, otherwise by `phd_id`.
    intra_gap : float, default 0.6
        Horizontal distance between adjacent bar centers.
    bar_width : float, default 0.5
        Thickness of each bar.
    color_confirmed : str, default "tab:orange"
        Face color for confirmed bars.
    color_not_confirmed : str, default "tab:red"
        Face color for not-confirmed bars.
    """

    _REQUIRED_COLS: tuple[str, ...] = (
        "phd_id",
        "phd_match_by",
        "contributor_name",
        "name_matches_open_alex",
        "contributor_confirmed",
        "n_shared_pubs",
        "n_shared_inst_grad",
    )

    _NO_CONTRIBUTOR = "No contributor listed in the NARCIS thesis metadata"
    _PHD_UNCONFIRMED = "Contributor check skipped because the PhD was not confirmed"
    _NOT_SEARCHED = "Contributor check not run"
    _LOCAL_NO_MATCH = "No matching coauthor on qualifying works around graduation"
    _NO_NAME_MATCH = "No contributor name match recorded in OpenAlex"
    _NAME_ONLY = "Name matched, with no shared works and no affiliation meeting confirmation rules"
    _UNQUALIFIED_WORKS = "Name matched and shared works found, but neither works nor affiliation met confirmation rules"
    _LOCAL_MATCH = "Coauthor name matched on a non-thesis work around graduation"
    _LOCAL_THESIS_MATCH = "Local name match on the thesis or a work with its title"
    _THESIS_COAUTHORSHIP = "Coauthorship on the thesis or a work with its title."
    _CONFIRMED_EVIDENCE = {
        "Qualifying shared publication.": "Non-thesis coauthorship around graduation only",
        "Shared affiliation at graduation.": "Shared affiliation around graduation only",
        "Shared affiliation at graduation and qualifying shared publication.":
            "Non-thesis coauthorship and shared affiliation around graduation",
        _THESIS_COAUTHORSHIP: "Coauthorship on the thesis or a work with its title",
        "Shared affiliation at graduation and coauthorship on the thesis or a work with its title.":
            "Shared affiliation and coauthorship on the thesis or a work with its title",
    }
    _OTHER_CONFIRMED = "Contributor confirmed with other or unrecorded evidence"
    _BAR_CATEGORIES = [
        _NO_CONTRIBUTOR, _PHD_UNCONFIRMED, _NOT_SEARCHED, _LOCAL_NO_MATCH, _NO_NAME_MATCH, _NAME_ONLY,
        _UNQUALIFIED_WORKS, _LOCAL_MATCH, _LOCAL_THESIS_MATCH, *_CONFIRMED_EVIDENCE.values(), _OTHER_CONFIRMED,
    ]
    CONFIRMATION_STACK_ORDER = [
        _NO_CONTRIBUTOR, _PHD_UNCONFIRMED, _NOT_SEARCHED,
        _NO_NAME_MATCH, _NAME_ONLY, _UNQUALIFIED_WORKS, _LOCAL_NO_MATCH,
        _CONFIRMED_EVIDENCE["Shared affiliation at graduation."],
        _CONFIRMED_EVIDENCE["Qualifying shared publication."],
        _CONFIRMED_EVIDENCE["Shared affiliation at graduation and qualifying shared publication."],
        _CONFIRMED_EVIDENCE[_THESIS_COAUTHORSHIP],
        _CONFIRMED_EVIDENCE["Shared affiliation at graduation and coauthorship on the thesis or a work with its title."],
        _LOCAL_MATCH, _LOCAL_THESIS_MATCH, _OTHER_CONFIRMED,
    ]

    # -----------------------------------------------------------------
    def __init__(
        self,
        df: pd.DataFrame,
        *,
        intra_gap: float = 0.6,
        bar_width: float = 0.5,
        color_confirmed: str = "tab:orange",
        color_not_confirmed: str = "tab:red",
    ) -> None:
        if not set(self._REQUIRED_COLS).issubset(df.columns):
            missing = set(self._REQUIRED_COLS) - set(df.columns)
            raise ValueError(f"DataFrame missing columns: {missing}")

        self.df = _normalize_plot_frame(df)
        self.intra_gap = intra_gap
        self.bar_width = bar_width
        self.color_confirmed = color_confirmed
        self.color_not_confirmed = color_not_confirmed

        self._prepare()

    # -----------------------------------------------------------------
    # public helpers
    # -----------------------------------------------------------------
    @property
    def n_contributors(self) -> int:
        return len(self.contrib_df)

    @property
    def n_confirmed_contributors(self) -> int:
        return self.contrib_df["contributor_confirmed"].sum()

    @property
    def n_phds_with_confirmed(self) -> int:
        return self.phd_flags["has_confirmed_contributor"].sum()

    # -----------------------------------------------------------------
    # main plot
    # -----------------------------------------------------------------
    def plot(self, *, ax: plt.Axes | None = None, include_empty: bool = True) -> plt.Axes:
        """Render the bar chart, optionally omitting zero-count categories."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 8))
        else:
            fig = ax.figure

        counts = self.match_counts
        if not include_empty:
            counts = counts.loc[counts.gt(0)]
        categories = counts.index
        x_pos = np.arange(len(categories)) * self.intra_gap
        unconfirmed = self.unconfirmed_counts.loc[categories]
        ax.bar(
            x_pos,
            unconfirmed,
            width=self.bar_width,
            color=self.color_not_confirmed,
            edgecolor="black",
        )
        bars = ax.bar(
            x_pos,
            self.confirmed_counts.loc[categories],
            bottom=unconfirmed,
            width=self.bar_width,
            color=self.color_confirmed,
            edgecolor="black",
        )
        ax.bar_label(bars, labels=counts, label_type="edge")

        ax.set_xticks(x_pos, categories, rotation=90)
        ax.set_ylabel("Number of contributor extraction rows")
        ax.set_xlabel("Contributor matching evidence or outcome")
        ax.set_title(
            f"{self.n_confirmed_contributors} confirmed contributors in "
            f"{self.n_contributors} extraction rows\n"
            f"{self.n_phds_with_confirmed} PhDs have ≥1 confirmed contributor",
            fontsize=10,
        )
        fig.suptitle("Contributor Matching Confirmation by Type", fontsize=12)

        ax.legend(
            handles=[
                plt.Line2D([], [], marker="s", linestyle="", color=self.color_not_confirmed,
                           label="Not confirmed"),
                plt.Line2D([], [], marker="s", linestyle="", color=self.color_confirmed,
                           label="Confirmed"),
            ],
            loc="upper left",
        )

        # ensure edge bars are fully visible
        if x_pos.size:
            ax.set_xlim(x_pos[0] - self.bar_width, x_pos[-1] + self.bar_width)
        fig.tight_layout()
        return ax

    # -----------------------------------------------------------------
    # internals
    # -----------------------------------------------------------------
    def _determine_category_row(self, row: pd.Series) -> str:
        lookup_method = row.get("contributor_lookup_method")
        if row["contributor_confirmed"]:
            evidence = row.get("sup_match_by")
            if lookup_method == "local_coauthor":
                return self._LOCAL_THESIS_MATCH if evidence == self._THESIS_COAUTHORSHIP else self._LOCAL_MATCH
            return self._CONFIRMED_EVIDENCE.get(evidence, self._OTHER_CONFIRMED)
        source_rank = row.get("contributor_rank")
        if row.get("contributor_name_narcis") == "" and (pd.isna(source_rank) or not str(source_rank).strip()):
            return self._NO_CONTRIBUTOR
        if not row["phd_match_by"]:
            return self._PHD_UNCONFIRMED
        if lookup_method == "not_searched":
            return self._NOT_SEARCHED
        if lookup_method == "local_coauthor":
            return self._LOCAL_NO_MATCH
        if not row["name_matches_open_alex"]:
            return self._NO_NAME_MATCH
        if row["n_shared_pubs"] > 0:
            return self._UNQUALIFIED_WORKS
        return self._NAME_ONLY

    def _prepare(self) -> None:
        # -----------------------------------------------------------------
        # 1) categorise each row
        # -----------------------------------------------------------------
        self.df["match_category"] = pd.Series(
            [self._determine_category_row(row) for _, row in self.df.iterrows()],
            index=self.df.index, dtype=object,
        )

        # -----------------------------------------------------------------
        # 2) contributor-level frame
        # -----------------------------------------------------------------
        phd_key = "integer_id" if "integer_id" in self.df.columns else "phd_id"
        self.contrib_df = self.df[list(dict.fromkeys([
            phd_key, "phd_id", "match_category", "contributor_name", "contributor_confirmed",
        ]))].copy()

        # -----------------------------------------------------------------
        # 3) flags per PhD: any confirmed contributor?
        # -----------------------------------------------------------------
        row_is_confirmed = self.contrib_df["contributor_confirmed"]
        self.phd_flags = (
            row_is_confirmed.groupby(self.contrib_df[phd_key], dropna=False).any()
            .rename("has_confirmed_contributor")
            .reset_index()
        )

        # -----------------------------------------------------------------
        # 4) bar heights
        # -----------------------------------------------------------------
        self.confirmed_counts = (
            self.contrib_df.loc[row_is_confirmed, "match_category"]
            .value_counts()
            .reindex(self._BAR_CATEGORIES, fill_value=0)
        )
        self.unconfirmed_counts = (
            self.contrib_df.loc[~row_is_confirmed, "match_category"]
            .value_counts()
            .reindex(self._BAR_CATEGORIES, fill_value=0)
        )
        self.match_counts = self.confirmed_counts + self.unconfirmed_counts


# -----------------------------------------------------------------
# USAGE
# -----------------------------------------------------------------
# contrib_plotter = ContributorMatchPlotter(extraction_df)
# ax = contrib_plotter.plot()
# plt.show()
