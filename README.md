# Complex Cash–Karp pairs of orders six and seven

Code and data of the paper

> V. Rybin, I. Babkin, A. Karimov, S. S. Muni, D. Butusov. *Complex Cash–Karp Pairs of Orders Six and Seven.*
> Submitted to Mathematics (MDPI).

The pairs are explicit Runge–Kutta methods with complex coefficients applied to a real system y' = f(t, y).
After every step only the real part of the result is kept. The six-stage pairs have the orders 6(5) and the
eight-stage pairs 7(6), two stages fewer than the real pairs of these orders, and all of them carry complete
Cash–Karp cascades of embedded solutions down to order one. The companion paper on the projected methods of
orders five to eight is at
[Complex-Runge-Kutta-methods-order-5-8](https://github.com/WyacheslawRybin/Complex-Runge-Kutta-methods-order-5-8).

## The pairs

`tableaux/cck_tableaux.json` contains the four pairs with 45 digits: the strictly lower triangular matrix `A`
and the weights of all levels, every coefficient given as `[real part, imaginary part]`. The levels on four or
fewer stages (CCK6) and five or fewer stages (CCK7) are minimum-norm weights.

| Pair | Stages | Levels (stages, order) | E of the propagated level | max \|coef\| |
|---|---|---|---|---|
| CCK6-opt(5) | 6 | (6,6) (5,5) (4,4) (3,3) (2,2) (1,1) | 7.61e-4 | 1.68 |
| CCK6-s(5) | 6 | as above | 1.72e-3 | 0.575 |
| CCK7-opt(6) | 8 | (8,7) (7,6) (6,5) (5,4) (4,3) (3,2) (2,2) (1,1) | 8.70e-6 | 5.00 |
| CCK7-s(6) | 8 | as above | 3.39e-5 | 0.471 |

One step with level ℓ: `k_i = f(t_n + c_i h, y_n + h Σ_j a_ij k_j)`, `y_{n+1} = Re(y_n + h Σ_i b_i k_i)`, with
`c = A·1`. The right-hand side must be holomorphic near the real solution (see the Limitations section of the
paper). CCK6-opt(5) is the pair with the smallest measured error constants, CCK7-opt(6) the pair with the
smallest error constant under max|coef| ≤ 5, and the -s pairs have the smallest coefficients found.

## Layout

| Path | Contents |
|---|---|
| `tableaux/` | the four pairs with 45 digits |
| `code/verify/` | independent check of all theoretical results: rooted trees and order conditions (`rk_trees.py`), invariants (`verify_basic.py`), linear stability (`verify_stability.py`), the interval Krawczyk proofs of the theorem on the six-stage pairs and of their cascades in Arb ball arithmetic (`krawczyk_cck6.py`), ranks with singular-value gaps (`sv_gaps.py`), cascades (`cascade7.py`), variable-step runs (`adaptive_check.py`, also with the PI controller), measured error constants (`measure_check.py`) |
| `code/extra/` | break-even ratio κ* (`kappa_cross.py`), ratio of the error estimate to the true local error (`est_ratio.py`), larger systems (`large.py`), latency model of a parallel datapath (`latency.py`), distance of the complex stages to the branch cut (`branch.py`), numbers of the fronts E_min(B) and measured constants of the front tableaux (`front_numbers.py`) |
| `code/bench/` | C++ timing benchmark (`gen_coeffs.py` writes `coeffs.h`, `bench.cpp`, `build_bench.bat` for MSVC) |
| `code/search_cck7s.py`, `code/make_cck7s.py` | search of CCK7-s(6) and its refinement to 100 digits |
| `code/tables.py`, `code/make_appendix.py` | the numbers quoted in the paper (`data/numbers.json`); the LaTeX tables and the coefficient appendix are written to `paper/` when run, and are not stored in the repository |
| `code/export_csv.py`, `matlab/plot_figures.m`, `matlab/figs/` | the figures: CSV inputs written by Python, plotted in MATLAB (R2020a or newer, one section per figure), and the resulting PDF files |
| `code/legacy/` | test problems and fast numpy order conditions taken unchanged from the earlier papers |
| `code/paths.py` | locations of all inputs |
| `inputs/` | data taken from the earlier papers: tableaux of CCK6-opt(5), CCK6-s(5), CCK7-opt(6) and of the reference methods, embedded weights of CRK6-opt(4), CRK7-opt(5) and RK6-opt(4), stored fixed-step runs of the reference methods, fronts E_min(B), reference solutions |
| `data/` | all results of this paper; `numbers.json` collects the numbers quoted in the text |

## Reproduction

Python 3.12 with the packages of `requirements.txt`:

```
pip install -r requirements.txt
cd code/verify
python verify_basic.py        # invariants, (W), b + d/(1 - c6); printed digits if make_appendix.py was run
python krawczyk_cck6.py       # Theorem on CCK6 and the cascades, about 5 s
python sv_gaps.py             # ranks, about 5 min
python cascade7.py            # cascades, about 5 min
python verify_stability.py
python adaptive_check.py 8    # variable step, 8 processes, about 1 min
python adaptive_check.py 8 pi # the same with the PI controller
python measure_check.py cck7  # measured constants of CCK7, 45 digits, about 30 min
cd ../extra
python kappa_cross.py; python kappa_cross.py pi; python est_ratio.py; python large.py 8
python latency.py; python branch.py 8
cd ..
python tables.py; python make_appendix.py
python extra/front_numbers.py; python export_csv.py
cd ../matlab                  # then in MATLAB, from this folder: run plot_figures.m (all sections)
```

The searches of the pairs CCK6 and CCK7(6), the optimization chains of the fronts and the stored fixed-step runs
of the reference methods were carried out for the earlier papers and are included as inputs. The timings in
`data/bench_*.csv` were measured on one core of an Intel Core i7-10750H.

## License

MIT, see `LICENSE`.
