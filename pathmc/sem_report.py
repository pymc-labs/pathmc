#   Copyright 2025 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""A publication-style results table for measurement models.

:class:`SEMReport` lays out a parameter table the way lavaan's ``summary()``
and APA-style SEM tables do: a header with the sample, the sampler
diagnostics and the fit measures, then one section each for loadings,
structural paths, covariances, variances, intercepts and defined
parameters. It renders to HTML (notebooks), Markdown, LaTeX (booktabs) and
plain text from one list of formatted rows.
"""

from __future__ import annotations

import html
import math
import warnings
from collections.abc import Set
from dataclasses import dataclass, field

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr

from pathmc.idata import hdi_label
from pathmc.reprs import _CSS
from pathmc.sem_results import SECTIONS, FitMeasures, SEMFit, parameter_frame

__all__ = ["SEMReport"]


@dataclass(frozen=True)
class _Line:
    """One displayed row: a section title, a group title or a parameter."""

    kind: str
    label: str
    cells: tuple[str, ...] = ()


def _dot(name: str, residual: bool) -> str:
    """lavaan's prefix for a residual (co)variance or intercept."""
    return f".{name}" if residual else name


@dataclass
class SEMReport:
    """Parameter estimates of a measurement model, ready to publish.

    Create it with :meth:`pathmc.PathModel.sem_report`. Print it, show it in
    a notebook, or export it with :meth:`to_latex`, :meth:`to_markdown` or
    :meth:`to_frame`.

    Attributes
    ----------
    table : pd.DataFrame
        The tidy parameter table (:meth:`pathmc.PathModel.parameter_table`).
    fit : FitMeasures or None
        Posterior fit measures, or ``None`` when they were not requested.
    header : dict[str, str]
        Model facts shown above the table, in display order.
    hdi_prob : float
        Mass of the reported highest-density intervals.
    decimals : int
        Decimal places of every estimate.
    diagnostics : bool
        Whether the r-hat and bulk-ESS columns are shown.
    """

    table: pd.DataFrame
    fit: FitMeasures | None
    header: dict[str, str] = field(default_factory=dict)
    hdi_prob: float = 0.94
    decimals: int = 3
    diagnostics: bool = True

    @property
    def columns(self) -> list[str]:
        """Displayed column headers."""
        label = hdi_label(self.hdi_prob)
        cols = [
            "Parameter",
            "Estimate",
            "SD",
            f"{label} low",
            f"{label} high",
            "Std.all",
        ]
        if self.diagnostics:
            cols += ["R-hat", "ESS bulk"]
        return cols

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of the tidy parameter table."""
        return self.table.copy()

    def _number(self, value: float) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return ""
        return f"{value:.{self.decimals}f}"

    def _cells(self, row: pd.Series) -> tuple[str, ...]:
        estimate = self._number(row["mean"])
        if row["fixed"]:
            cells = [estimate, "fixed", "", "", self._number(row["std_all"])]
            diagnostics = ["", ""]
        else:
            cells = [
                estimate,
                self._number(row["sd"]),
                self._number(row["hdi_low"]),
                self._number(row["hdi_high"]),
                self._number(row["std_all"]),
            ]
            ess = row["ess_bulk"]
            diagnostics = [
                "" if math.isnan(row["r_hat"]) else f"{row['r_hat']:.3f}",
                "" if math.isnan(ess) else f"{ess:.0f}",
            ]
        return tuple(cells + diagnostics if self.diagnostics else cells)

    def lines(self) -> list[_Line]:
        """The displayed rows, in order."""
        out: list[_Line] = []
        for section in SECTIONS:
            rows = self.table[self.table["section"] == section]
            if rows.empty:
                continue
            out.append(_Line("section", section))
            group = None
            for _, row in rows.iterrows():
                label = row["label"]
                suffix = f" ({label})" if isinstance(label, str) and label else ""
                if section in ("Latent variables", "Regressions", "Covariances"):
                    title = f"{_dot(row['lhs'], row['residual'])} {row['op']}"
                    if title != group:
                        out.append(_Line("group", title))
                        group = title
                    name = f"{_dot(row['rhs'], row['residual'])}{suffix}"
                elif section == "Defined parameters":
                    name = f"{row['lhs']} := {row['rhs']}"
                else:
                    name = _dot(row["lhs"], row["residual"])
                out.append(_Line("param", name, self._cells(row)))
        return out

    def _notes(self) -> list[str]:
        notes = [
            f"Estimates are posterior means; intervals are {hdi_label(self.hdi_prob)}s.",
            "Std.all standardises by the model-implied SDs of both variables.",
        ]
        if self.table["fixed"].any():
            notes.append("Rows marked fixed are set by the identification.")
        if (self.table["residual"]).any():
            notes.append("A leading '.' marks a residual (co)variance or an intercept.")
        return notes

    def _header_lines(self) -> list[str]:
        return [f"{key}: {value}" for key, value in self.header.items()]

    def to_markdown(self) -> str:
        """Render as a GitHub-flavoured Markdown table with a header list."""
        cols = self.columns
        width = len(cols)
        out = [f"- {line}" for line in self._header_lines()]
        if out:
            out.append("")
        out.append("| " + " | ".join(cols) + " |")
        out.append("|" + "|".join([":---"] + ["---:"] * (width - 1)) + "|")
        for line in self.lines():
            if line.kind == "section":
                out.append(f"| **{line.label}** |" + " |" * (width - 1))
            elif line.kind == "group":
                out.append(f"| *{line.label}* |" + " |" * (width - 1))
            else:
                label = line.label.replace("|", "\\|")
                out.append(f"| &nbsp;&nbsp;{label} | " + " | ".join(line.cells) + " |")
        out.append("")
        out.extend(f"*{note}*" for note in self._notes())
        return "\n".join(out)

    def to_latex(self, caption: str | None = None, label: str | None = None) -> str:
        """Render as a LaTeX ``table`` with booktabs rules.

        Parameters
        ----------
        caption : str, optional
            ``\\caption`` text.
        label : str, optional
            ``\\label`` key.

        Returns
        -------
        str
            A ``table`` environment; it needs ``\\usepackage{booktabs}``.
        """
        cols = self.columns
        width = len(cols)
        spec = "l" + "r" * (width - 1)
        out = [r"\begin{table}[htbp]", r"\centering"]
        if caption:
            out.append(rf"\caption{{{_latex(caption)}}}")
        if label:
            out.append(rf"\label{{{label}}}")
        out.append(rf"\begin{{tabular}}{{{spec}}}")
        out.append(r"\toprule")
        out.append(" & ".join(_latex(c) for c in cols) + r" \\")
        out.append(r"\midrule")
        first = True
        for line in self.lines():
            if line.kind == "section":
                if not first:
                    out.append(r"\addlinespace")
                first = False
                out.append(
                    rf"\multicolumn{{{width}}}{{l}}{{\textit{{{_latex(line.label)}}}}} \\"
                )
            elif line.kind == "group":
                out.append(rf"\quad {_latex(line.label)}" + " &" * (width - 1) + r" \\")
            else:
                cells = " & ".join(_latex(c) for c in line.cells)
                out.append(rf"\qquad {_latex(line.label)} & {cells} \\")
        out.append(r"\bottomrule")
        out.append(r"\end{tabular}")
        notes = [*self._header_lines(), *self._notes()]
        out.append(r"\par\smallskip")
        out.append(
            r"\begin{minipage}{\linewidth}\footnotesize "
            + " ".join(_latex(n if n.endswith(".") else f"{n}.") for n in notes)
            + r"\end{minipage}"
        )
        out.append(r"\end{table}")
        return "\n".join(out)

    def to_text(self) -> str:
        """Render as aligned plain text, in the layout of lavaan's ``summary()``."""
        lines = self.lines()
        cols = self.columns
        label_width = max(
            [len(cols[0])]
            + [len(line.label) + (4 if line.kind == "param" else 2) for line in lines]
        )
        widths = [len(c) for c in cols[1:]]
        for line in lines:
            for i, cell in enumerate(line.cells):
                widths[i] = max(widths[i], len(cell))
        out = list(self._header_lines())
        if out:
            out.append("")
        out.append(
            cols[0].ljust(label_width)
            + "".join(f"  {c:>{w}}" for c, w in zip(cols[1:], widths, strict=True))
        )
        for line in lines:
            if line.kind == "section":
                out.append("")
                out.append(f"{line.label}:")
            elif line.kind == "group":
                out.append(f"  {line.label}")
            else:
                out.append(
                    f"    {line.label}".ljust(label_width)
                    + "".join(
                        f"  {c:>{w}}" for c, w in zip(line.cells, widths, strict=True)
                    )
                )
        out.append("")
        out.extend(self._notes())
        return "\n".join(out)

    def __str__(self) -> str:
        return self.to_text()

    def __repr__(self) -> str:
        try:
            return self.to_text()
        except Exception:
            return f"<{type(self).__name__}>"

    def _repr_html_(self) -> str:
        try:
            return self.to_html()
        except Exception:
            return f"<pre>{html.escape(repr(self))}</pre>"

    def to_html(self) -> str:
        """Render as an HTML table with section and group rows."""
        cols = self.columns
        width = len(cols)
        head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
        body = []
        for line in self.lines():
            label = html.escape(line.label)
            if line.kind == "section":
                body.append(
                    f'<tr><th colspan="{width}" style="text-align:left;'
                    f'padding-top:8px">{label}</th></tr>'
                )
            elif line.kind == "group":
                body.append(
                    f'<tr><td colspan="{width}" style="padding-left:12px">'
                    f"<i>{label}</i></td></tr>"
                )
            else:
                cells = "".join(
                    f'<td style="text-align:right">{html.escape(c)}</td>'
                    for c in line.cells
                )
                body.append(
                    f'<tr><td style="padding-left:24px">{label}</td>{cells}</tr>'
                )
        header = "".join(
            f"<div>{html.escape(line)}</div>" for line in self._header_lines()
        )
        notes = "".join(
            f'<div class="pathmc-result-footer">{html.escape(n)}</div>'
            for n in self._notes()
        )
        return (
            f"{_CSS}"
            f'<div class="pathmc-result-title">SEM results</div>'
            f'<div class="pathmc-result-footer">{header}</div>'
            f'<table class="pathmc-result"><thead><tr>{head}</tr></thead>'
            f"<tbody>{''.join(body)}</tbody></table>{notes}"
        )


_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _latex(text: str) -> str:
    """Escape LaTeX's special characters."""
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in str(text))


def build_sem_report(
    fit: SEMFit,
    idata: xr.DataTree,
    *,
    formulation: str,
    identification: str,
    unit_factors: Set[str],
    hdi_prob: float,
    decimals: int,
    diagnostics: bool,
    fit_measures: bool,
    loo: bool,
    random_seed: int | np.random.Generator | None,
) -> SEMReport:
    """Assemble the header and parameter table of :meth:`PathModel.sem_report`."""
    table = parameter_frame(fit.rows, hdi_prob=hdi_prob)
    if identification == "marker" and unit_factors:
        identification = f"marker; unit variance: {', '.join(sorted(unit_factors))}"
    post = idata["posterior"]
    header = {
        "Observations": f"{len(fit.data)}",
        "Free parameters": f"{fit.free_parameter_count()}",
        "Formulation": formulation,
        "Identification": identification,
        "Draws": f"{post.sizes['chain']} chains x {post.sizes['draw']}",
    }
    free = table[~table["fixed"]]
    if free["r_hat"].notna().any():
        header["Max r-hat"] = f"{free['r_hat'].max():.3f}"
    header["Min bulk ESS"] = f"{free['ess_bulk'].min():.0f}"
    if "sample_stats" in idata and "diverging" in idata["sample_stats"]:
        header["Divergences"] = (
            f"{int(idata['sample_stats']['diverging'].to_numpy().sum())}"
        )
    measures = None
    if fit_measures:
        measures = fit.fit_measures(random_seed=random_seed)
        header["Chi-square (posterior mean)"] = (
            f"{float(np.mean(measures.chi2)):.{decimals}f} on {measures.df} df"
        )
        header["PPP"] = f"{measures.ppp:.{decimals}f}"
        header["CRMR"] = f"{measures.crmr_mean:.{decimals}f}"
        header["BRMSEA"] = f"{float(np.mean(measures.brmsea)):.{decimals}f}"
    if (
        loo
        and formulation == "marginal"
        and "log_likelihood" in idata
        and "sem_obs" in idata["log_likelihood"]
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = az.loo(idata, var_name="sem_obs")
        header["LOO ELPD"] = (
            f"{float(result.elpd):.{decimals}f} (SE {float(result.se):.{decimals}f})"
        )
    return SEMReport(
        table=table,
        fit=measures,
        header=header,
        hdi_prob=hdi_prob,
        decimals=decimals,
        diagnostics=diagnostics,
    )
