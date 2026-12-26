# Which Experts Should Be Asked Again?

Code and data for the article *Which Experts Should Be Asked Again? Safety Margins for Group Decisions With Multiple Criteria* by Hoang Nam Nguyen (University of Science, Vietnam National University, Ho Chi Minh City, Viet Nam; ORCID [0000-0001-7743-0779](https://orcid.org/0000-0001-7743-0779)).

A panel of experts has weighed the criteria of a decision and a winner has emerged. The program in this folder implements the algorithm RECALL (Robust Expert CALL List) of the article. It solves the robust expert selection (RES) problem and tells you

- how safe the winner is: the average error of the stated weights, in points per expert, below which the winner is certain to stay first;
- which experts to ask again when there is time for a few more calls;
- whether this list is the best one against all rivals together, and the best list if it is not;
- which criteria to look at when an expert is asked to confirm the weights.

## Use it for your own panel

You need Python 3 with numpy, scipy and matplotlib:

```
pip install -r requirements.txt
```

Run all scripts from inside this folder. The example gives the call list of the article:

```
python call_list.py example_weights.csv example_scores.csv 10
```

The output begins with

```
Verdict: Germany is best for 71 of 107 experts.
...
Ask these 10 experts again to confirm their complete weights.  If all confirm, the margin grows to 1.96 points.
Check passed: the list is best against all rivals together.
```

For your own panel, replace the two files:

| Input | Content |
|---|---|
| weights file | one row per expert: a name, then one weight per criterion |
| scores file | one row per alternative: a name, then one score per criterion (larger is better) |
| last number | how many experts can be asked again |

The criteria must have the same names in both files.

## Which script gives which result

Numbers with an S are in the supporting information of the article.

| Script | Result |
|---|---|
| `run_panel_numbers.py` | margins of both panels, interval margins (Appendix A), call list, margins after the calls (Tables 4, 5 and S7) |
| `make_figure_1.py` | Figure 1 |
| `make_figure_2.py` | Figure 2: function of Theorem 2, margins against every rival for 0 to 53 calls |
| `make_figure_3.py` | Figure 3; it reads the saved results `verdict_panels.csv` (from `run_verdict.py`) and `callback_average_K4.json`, `callback_average_K8.json` (from `run_callback3.py`), which are included |
| `run_verdict.py` | all rivals together: Proposition 1 and the check against complete enumeration, 200 random panels (Section 4.6, Table S8, Figure 3(a)), margins for whole moves, examples with two rivals (Table 3) and with an infinite bound; about 4 minutes |
| `run_ratio.py` | calls that settle only a comparison (Section 4.4, Table S1) |
| `run_callback5.py` | Table S2, resampling, size of the panel |
| `run_callback3.py` | Tables S9 and S10 and Figure 3(b): run it with `3000 4 94` and with `3000 8 98` (about 5 minutes each) |
| `run_callback4.py` | Table S1 (reduced errors) and Table A1 in Appendix A (example with six experts) |
| `run_rankings.py` | Table S3 (only rankings of the criteria are known) |
| `run_callback.py` | the rule of Theorem 2 against a complete enumeration |
| `run_lp_check.py` | the sorting rule against a linear programming solver, Theorem 2(c) |
| `run_callback2.py`, `run_callback6.py` | simple rules, margins against the most dangerous rival only; random lists of ten |
| `run_checks_text.py` | single statements of the text, Example 2 |
| `run_factor2.py`, `run_exp_gap.py` | Theorem 3 on random panels, ratio of the two margins |
| `run_case.py` | writes `case_results.json`; run it before the next row |
| `run_plan.py`, `run_noise.py`, `run_bias.py` | most harmful error pattern, random errors and shared bias (Table S5) |
| `run_rounding.py`, `run_aviation_rounding.py` | effect of rounded scores and weights (the first takes about 7 minutes) |
| `run_countryset.py` | adding the countries ranked 11 to 15 |
| `run_aviation.py` | second panel |

The modules are `fast.py` (shifts and margins), `callback.py` (margin after confirmations, best call list against one rival), `verdict.py` (best call list against all rivals, margin for whole moves) and `drsmaa.py` (reference implementation).

**Units.** `call_list.py`, `run_panel_numbers.py`, `run_callback4.py`, `run_callback5.py`, `run_checks_text.py`, `run_ratio.py`, `run_verdict.py` (parts 3 to 5), `make_figure_1.py` and `make_figure_2.py` print points of weight, as in the article. The other scripts print the l1-distance; 0.01 of l1-distance is 0.5 points.

## Data and sources

| File | Content | Source |
|---|---|---|
| `weights_vanroekel2017.csv` | weights of 107 logistics experts | van Roekel (2017), Appendix C |
| `lpi2016_top15.csv` | component scores of the Logistics Performance Index 2016 | Arvis et al. (2016), World Bank |
| `weights_vansanten2024_local.csv` | weights of 10 aviation stakeholders | van Santen (2024), Figure G.1 |
| `scores_vansanten2024.csv` | scores of three aviation technologies | van Santen (2024), Chapter 7 |
| `example_weights.csv`, `example_scores.csv` | the logistics panel in the format of `call_list.py` | the first two files |

The numbers were transcribed from these publications. If you use them, please cite the original sources:

- Arvis, J.-F., Saslavsky, D., Ojala, L., Shepherd, B., Busch, C., Raj, A., & Naula, T. (2016). *Connecting to compete 2016: Trade logistics in the global economy*. World Bank. https://doi.org/10.1596/24598
- Rezaei, J., van Roekel, W. S., & Tavasszy, L. (2018). Measuring the relative importance of the logistics performance index indicators using Best Worst Method. *Transport Policy, 68*, 158–169. https://doi.org/10.1016/j.tranpol.2018.05.007
- van Roekel, W. S. (2017). *Improving the Logistics Performance Index (LPI) by assigning weights to its six core components, using the Best-Worst Method* [Master's thesis, Delft University of Technology].
- van Santen, T. (2024). *Determining stakeholders' preferences towards sustainable aviation technologies: A Bayesian best-worst method in assessing sustainable aviation technologies preferences* [Master's thesis, Delft University of Technology].

## License

The code is under the MIT License (see `LICENSE`). The license does not cover the data files; the rights to the data stay with the original sources.
