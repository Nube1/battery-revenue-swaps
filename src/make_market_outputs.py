"""Tables and figure for the observed-price section, from results/markets.json."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / "results" / "markets.json").read_text())
S = json.loads((ROOT / "results" / "results.json").read_text())
AU, GB = D["Australia"], D["Great Britain"]
NAME = {"NSW1": "New South Wales", "QLD1": "Queensland", "SA1": "South Australia", "TAS1": "Tasmania", "VIC1": "Victoria", "GB": "Great Britain"}
m = lambda s: s.replace("-", "$-$")
pc = lambda x: m(f"{100 * x:.1f}") + r"\%"
k = lambda x: m(f"{x / 1000:.1f}")


def table(name, caption, label, cols, head, rows, note):
    body = "\n".join(" & ".join(r) + r"\\" if isinstance(r, list) else r for r in rows)
    (ROOT / "tables" / f"{name}.tex").write_text(
        "\\begin{table}[htbp]\n\\caption{%s}\\label{%s}\n\\small\n\\begin{tabular*}{\\textwidth}{@{}%s@{}}\n\\toprule\n%s\\\\\n\\midrule\n%s\n"
        "\\bottomrule\n\\end{tabular*}\n\\par\\vspace{2pt}{\\footnotesize\\noindent %s\\par}\n\\end{table}\n" % (caption, label, cols, head, body, note))


row = lambda r, n: [n, k(r["feasible"]), k(r["trained_clock"]), k(r["clock"]), k(r["hindsight"]), pc(r["premium"]), pc(r["trained_clock_gap"]), pc(r["gross_drop_80"])]
ci = lambda c, x: "[%s, %s]" % tuple(m(f"{100 * v:.0f}") for v in c["pooled"][x]["ci95"])
cir = lambda c: ["\\quad 95\\% interval (\\%)", "", "", "", "", ci(c, "hindsight_premium"), ci(c, "trained_clock_gap"), ci(c, "gross_drop_0.8")]
table("markets", "Out-of-sample results on observed prices, 2022 Q4 to 2025 Q4. Net margins in thousand local currency (A\\$ or \\pounds) per MW-year.", "tab:markets",
      "l@{\\extracolsep{\\fill}}rrrrrrr", "& Forecast & Trained & Fixed & Hind- & Hindsight & Trained & Gross drop\\\\\nRegion & policy & clock & clock & sight & premium & clock gap & at $\\theta=0.8$",
      [row(r, NAME.get(r["region"], "Australian average")) for r in AU["rates"]] + [cir(AU), "\\midrule", row(GB["rates"][0], "Great Britain"), cir(GB)],
      "The premium and gap are relative to the forecast policy. The forecast policy and trained clock use only the previous four quarters. Wear cost is A\\$20/MWh in Australia and \\pounds10/MWh in Great Britain. "
      "Intervals resample whole quarters, keeping regions together (5,000 replicates; 13 quarters).")
sens = [n for n in AU["sensitivity"]]
g = lambda c, n: [pc(c["sensitivity"][n][x]) for x in ("premium", "trained_clock_gap", "gross_drop_80")] if n in c["sensitivity"] else ["--"] * 3
table("markets_sensitivity", "Sensitivity of the observed-price results to the forecasting model and wear cost.", "tab:marketsens", "l@{\\extracolsep{\\fill}}rrrrrr",
      "& \\multicolumn{3}{c}{Australia} & \\multicolumn{3}{c}{Great Britain}\\\\\n & Hindsight & Trained & Gross & Hindsight & Trained & Gross\\\\\nSpecification & premium & clock gap & drop & premium & clock gap & drop",
      [[n] + g(AU, n) + g(GB, n) for n in sens],
      "Columns are defined as in Table~\\ref{tab:markets}. The baseline has ten price states, a smoothing weight of five observations and four training quarters. "
      "The last row adds 2026 Q1 and Q2, which are available for Australia only.")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.5), layout="constrained", width_ratios=[1.15, 1])
col = {"feasible": "#235589", "trained_clock": "#b16a3e", "clock": "#6b6b6b"}; mk = {"feasible": "o", "trained_clock": "s", "clock": "^"}
lab = {"feasible": "Forecast policy", "trained_clock": "Trained clock", "clock": "Fixed clock"}
rows_ = list(NAME); hs = S["rates"]["perfect_foresight"]
for j, rule in enumerate(col):
    c = [x for x in AU["capture"] + GB["capture"] if x["rule"] == rule]; y = np.array([rows_.index(x["region"]) for x in c]) + (j - 1) * .22
    v = np.array([x["share"] for x in c]); e = np.array([x["ci95"] for x in c])
    ax[0].errorbar(v, y, xerr=[v - e[:, 0], e[:, 1] - v], fmt=mk[rule], color=col[rule], ms=4.5, lw=1.1, label=lab[rule])
    if rule != "trained_clock":
        ax[0].plot(S["rates"]["optimal" if rule == "feasible" else "clock"] / hs, 6 + (j - 1) * .22, mk[rule], color=col[rule], ms=4.5, mfc="white")
ax[0].axvline(0, color="black", lw=.7); ax[0].axhline(5.5, color="#bbbbbb", lw=.7)
ax[0].set_yticks(range(7), [NAME[r] for r in rows_] + ["Synthetic model"]); ax[0].set_ylim(6.6, -.6)
ax[0].xaxis.set_major_formatter(PercentFormatter(1)); ax[0].grid(axis="x", alpha=.25); ax[0].set_axisbelow(True)
ax[0].set(xlabel="Share of hindsight net margin earned", title="(a) Value captured by feasible rules")
sh = [0, .25, .5, .7, .8, .9]
syn = {x["theta"]: x["gross_rate"] for x in S["owner_response"] if x["wear"] == 20}
for c, n, cl, mm in ((GB, "Great Britain", "#b16a3e", "s"), (AU, "Australia", "#235589", "o")):
    p = [c["pooled"][f"gross_drop_{t:g}"] for t in sh[1:]]; v = np.r_[1, [1 - x["estimate"] for x in p]]
    ax[1].fill_between(sh, np.r_[1, [1 - x["ci95"][1] for x in p]], np.r_[1, [1 - x["ci95"][0] for x in p]], color=cl, alpha=.18, lw=0)
    ax[1].plot(sh, v, marker=mm, color=cl, lw=1.5, ms=4.5, label=n)
ax[1].plot(sh, [syn[t] / syn[0] for t in sh], "--", marker="^", color="#6b6b6b", lw=1.2, ms=4.5, mfc="white", label="Synthetic model")
ax[1].set(xlabel="Swapped gross-revenue share", ylabel="Gross margin / unswapped gross margin", title="(b) Owner response to a gross swap", ylim=(0, 1.05))
ax[1].xaxis.set_major_formatter(PercentFormatter(1)); ax[1].yaxis.set_major_formatter(PercentFormatter(1)); ax[1].grid(alpha=.25); ax[1].legend(frameon=False, loc="lower left")
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower left", ncols=3, frameon=False)
fig.savefig(ROOT / "figures" / "markets.pdf", metadata={"CreationDate": None}); fig.savefig(ROOT / "figures" / "markets.png", dpi=200); plt.close(fig)
print("Wrote the observed-price tables and figure")
