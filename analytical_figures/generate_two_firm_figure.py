#!/usr/bin/env python3
"""Reproduce Figure 2 of Labor Cost Free-Riding in the Gig Economy.

Calculate the two-firm equilibrium as firm 1's share of a fixed total demand
varies, using the same equilibrium solver as the four-firm figure.
The accepted PDF vertices are used only for validation, never as curve inputs.
See README.md for equations, units, parameters, and reconstruction provenance.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

# The equilibrium solver lives in the four-firm script, next to this file.
# Importing it also selects matplotlib's non-interactive backend.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_four_firm_figure import COLORS, ROOT, equilibrium, linspace

import matplotlib
import matplotlib.pyplot as plt

TOTAL_DEMAND = 20.0  # mu = mu1 + mu2, jobs per hour
REVENUE = 30.0       # v
OUTSIDE_WAGE = 20.0  # w0
POINTS = 100         # evenly spaced demand shares, including 0 and 1


def outcome(share):
    """Pay and profit of both firms when firm 1 has this share of demand."""
    result = equilibrium([share * TOTAL_DEMAND, (1 - share) * TOTAL_DEMAND],
                         revenue=REVENUE, outside_wage=OUTSIDE_WAGE)
    pay, profit = result["pay"], result["profit"]
    return {"rho": result["rho"],
            "pay_1": pay[0], "pay_2": pay[1],
            "pay_average": share * pay[0] + (1 - share) * pay[1],
            "profit_1": profit[0], "profit_2": profit[1],
            "profit_total": profit[0] + profit[1]}


def validate():
    """Check closed-form solutions, firm symmetry, and accepted figure paths."""
    monopoly_pay = OUTSIDE_WAGE + math.sqrt(OUTSIDE_WAGE * (REVENUE - OUTSIDE_WAGE) / TOTAL_DEMAND)
    monopoly_profit = (math.sqrt((REVENUE - OUTSIDE_WAGE) * TOTAL_DEMAND) - math.sqrt(OUTSIDE_WAGE)) ** 2
    for share, firm in [(1.0, "1"), (0.0, "2")]:
        end = outcome(share)
        assert abs(end["pay_" + firm] - monopoly_pay) < 1e-10
        assert abs(end["profit_" + firm] - monopoly_profit) < 1e-10
        assert abs(end["pay_average"] - monopoly_pay) < 1e-10
    even = outcome(0.5)
    assert abs(even["rho"] - 0.6) < 1e-12
    assert abs(even["pay_1"] - 22.5) < 1e-12 and abs(even["pay_2"] - 22.5) < 1e-12
    assert abs(even["profit_1"] - 45.0) < 1e-10 and abs(even["profit_2"] - 45.0) < 1e-10
    for share in linspace(0, 1, POINTS):
        left, right = outcome(share), outcome(1 - share)
        for kind in ["pay", "profit"]:
            assert abs(left[kind + "_1"] - right[kind + "_2"]) < 1e-9

    errors = {}
    vertex_count = 0
    reference = ROOT / "data" / "two_firm_reference_vertices.csv"
    with reference.open(newline="") as stream:
        for row in csv.DictReader(stream):
            x, expected = float(row["x"]), float(row["y"])
            error = abs(outcome(x)[row["series"]] - expected)
            key = row["figure"] + "/" + row["series"]
            errors[key] = max(errors.get(key, 0.0), error)
            vertex_count += 1
            if error > 1e-5:
                raise AssertionError(f"Accepted-figure mismatch: {key}, x={x}, error={error}")
    expected_series = {f"twofirms_{suffix}/{kind}_{name}"
                       for suffix, kind, last in [("price", "pay", "average"), ("profit", "profit", "total")]
                       for name in ["1", "2", last]}
    if set(errors) != expected_series or vertex_count != 600:
        raise AssertionError("Expected all six accepted curves and 600 reference vertices.")
    return dict(monopoly_symmetric_and_mirror_checks="passed",
                accepted_pdf_vertices=vertex_count,
                accepted_pdf_vertex_tolerance_dollars=1e-5,
                maximum_absolute_error_by_series=errors)


def generate(directory):
    shares = linspace(0, 1, POINTS)
    results = [outcome(share) for share in shares]
    columns = ["pay_1", "pay_2", "pay_average", "profit_1", "profit_2", "profit_total"]
    with (directory / "twofirms_values.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["share_1", "completion_rate"] + columns)
        for share, result in zip(shares, results):
            writer.writerow([share, result["rho"]] + [result[c] for c in columns])

    # Match the accepted 4-by-3-inch panels and their margins.
    rectangles = {
        "price": [32.220840 / 288, 32.654646 / 216, 251.747131 / 288, 180.510709 / 216],
        "profit": [32.198340 / 288, 32.654646 / 216, 251.769631 / 288, 180.510709 / 216],
    }
    panels = [
        ("price", "Workers' pay rate ($)", [20, 21, 22, 23, 24],
         [("pay_1", r"firm 1 $p_1$"), ("pay_2", r"firm 2 $p_2$"), ("pay_average", r"average pay $P$")],
         dict(loc="lower right", bbox_to_anchor=(1.0, 0.2))),
        ("profit", "Firms hourly profit ($)", [0, 20, 40, 60, 80],
         [("profit_1", r"firm 1 $\pi(p_1)$"), ("profit_2", r"firm 2 $\pi(p_2)$"),
          ("profit_total", r"total $\pi(p_1)+\pi(p_2)$")],
         dict(loc="lower center")),
    ]
    for suffix, ylabel, yticks, series, legend in panels:
        fig = plt.figure(figsize=(4, 3))
        ax = fig.add_axes(rectangles[suffix])
        ax.set_xlabel(r"$\mu_1/\mu$")
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, color="#e0e0e0", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.margins(x=0.03, y=0.03)
        for color, (column, label) in zip(COLORS, series):
            ax.plot(shares, [r[column] for r in results], color=color, label=label)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
        ax.set_yticks(yticks)
        ax.legend(fancybox=False, framealpha=1, edgecolor="black", **legend)
        name = "twofirms_" + suffix
        fig.savefig(directory / (name + ".pdf"),
                    metadata={"Title": name, "Author": "Zhen Lian, Sébastien Martin, Garrett van Ryzin"})
        fig.savefig(directory / (name + ".png"), dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "generated")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 11, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "lines.linewidth": 0.9,
                         "xtick.direction": "in", "ytick.direction": "in", "axes.linewidth": 0.9,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})
    report = validate()
    generate(args.output_dir)
    report["python_plotting_library"] = "matplotlib " + matplotlib.__version__
    (args.output_dir / "twofirms_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("Wrote Figure 2's two PDFs, PNG previews, and numerical CSV to", args.output_dir)


if __name__ == "__main__":
    main()
