"""Write the journal's result sections from the audited tables."""
from pathlib import Path
import re

root = Path(__file__).resolve().parent
tables = root / "tables"
text = (tables / "validation_results.tex").read_text(encoding="utf-8")
tab = re.findall(r"\\begin\{table\}.*?\\end\{table\}", text, flags=re.S)
assert len(tab) == 4
def style(t):
    return t.replace("[t]", "[htbp]").replace(r"\centering\begin", r"\centering\small\begin").replace(r"\begin{tabular}", r"\setlength{\tabcolsep}{4pt}\begin{tabular}")
generated = r"""\subsection{Generated instances: solution quality and elapsed time}
Table~\ref{tab:validation} compares three rankings after randomized search. The three times in each row correspond to the typed model, the fully tuned GOAL backbone, and the value--degree rule, in that order. The rule had a smaller mean gap and a shorter median time than the typed model at all six operating points; all six paired rule-minus-TOFR intervals are below zero. Tuned GOAL produced the smallest mean gap of the three on the 96- and 128-object RAP sets. Its inference and search pipeline took longer than the rule at both sizes.
""" + style(tab[0]) + r"""
\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{time_quality.pdf}
\caption{Mean optimality gap against median end-to-end time (logarithmic horizontal axis). Within each ranking, small, medium and large symbols denote 96, 128 and 240 objects. Each symbol is a separate operating point. CA denotes auctions and RAP resource allocation. Medians pool recorded instance evaluations; learned rankings include eight adaptation seeds per instance.}
\label{fig:time_quality}\end{figure}
Figure~\ref{fig:time_quality} includes frozen GOAL and shows how the empirical trade-off changes with size. Each point summarizes the full search pipeline.

\subsection{Adaptation and conflict-channel controls}
Table~\ref{tab:pairs} compares the greedy solutions before repair. Full tuning favored GOAL in all six comparisons; freezing its backbone reversed the sign of all six mean differences. The intervals for several frozen comparisons span zero. The direction of the comparison thus depends on the adaptation protocol. The two architectures have different numbers of trainable parameters.
""" + style(tab[1]).replace("[htbp]", "[H]").replace(r"\label{tab:pairs}", r"\label{tab:pairs}\par\vspace{5pt}") + r"""
Table~\ref{tab:mechanism} isolates three changes to the typed method. Removing or permuting the explicit relation did not yield a consistent direction of change across both tasks and controls. Restricting the independent-set and vertex-cover source generators to edge probability 0.20, instead of mixing 0.20 and 0.46, increased the RAP mean greedy gap by 4.95 percentage points at 96 objects. All these comparisons condition on the same target evaluation design.
""" + style(tab[2]) + r"""
\subsection{Classical solver operating points}
Table~\ref{tab:exact} gives feasible and proven-optimal counts, retaining runs that ended without a feasible incumbent. At the 50-ms solver limit, CP-SAT found a feasible solution for 37 of 48 smaller RAP instances and CBC for all 48. At 240 objects, CBC proved all 16 RAP optima within its one-second search limit but none of the 16 auction optima at that limit. On those auctions, CBC's one-second runs returned a mean gap of 1.88\% with median elapsed time of 1,015 ms; the value--degree rule returned a mean gap of 10.79\% in a median 4.9 ms. With a 30-second search limit CBC proved all 16 auction optima. A feasible solution, a small gap, and a proof of optimality have distinct computational costs here.
""" + style(tab[3])
(tables/"generated_results.tex").write_text(generated+"\n",encoding="utf-8")
auction=(tables/"cats_results.tex").read_text(encoding="utf-8")
t=re.search(r"\\begin\{table\}.*?\\end\{table\}",auction,flags=re.S).group()
pub=r"""Table~\ref{tab:cats} compares all six rankings on the twelve public files. The value--degree rule improved from a 15.67\% mean gap after greedy construction to 10.26\% after search. For the typed model the same stages reduced the gap from 27.84\% to 14.81\%. Search narrowed the difference without eliminating it in the pooled results.
""" +style(t)+r"""
Table~\ref{tab:distribution} separates these results by public bid distribution. Relative to the value--degree rule, the typed ranking improved the mean search gap by 1.73 percentage points on regions and increased it by 12.62 points on scheduling (differences computed before rounding). Each contrast describes three fixed files; the eight adaptation seeds are repeated evaluations on each file.
\begin{table}[htbp]\centering
\caption{Mean optimality gap (\%) after search in each public auction distribution. Each of three instances per row receives equal weight.}
\label{tab:distribution}
\begin{tabular}{lrrr}\toprule Distribution & Typed & Tuned GOAL & Value/degree\\\midrule
"""+(tables/"auction_breakdown.tex").read_text(encoding="utf-8")+r"""\bottomrule\end{tabular}
\end{table}
"""
(tables/"public_results.tex").write_text(pub+"\n",encoding="utf-8")
