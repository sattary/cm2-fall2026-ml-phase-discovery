# ML Phase Discovery: Geometric Audit of Autonomous Phase Search

IASBS Condensed Matter Physics 2, Fall 2026. Reza Sattary.
Repository: [github.com/sattary/cm2-fall2026-ml-phase-discovery](https://github.com/sattary/cm2-fall2026-ml-phase-discovery)

## Project overview

This project studies machine-learning methods for locating quantum phases and
checks the geometry behind their gradients. Two model systems are used. The
first is the transverse-field Ising chain with open boundaries, where an exact
Epstein adjoint gives the derivative of a loss with respect to the transverse
field and the quantum metric bounds that derivative. The second is a family
of two-dimensional Chern models built from harmonics on the Brillouin zone,
including a 50-parameter search space ("Chern-50") used in Suite 2.

Suite 1 benchmarks four generations of methods on the Ising chain and the
two-dimensional model: supervised classification, PCA and diffusion maps with
autoencoder anomaly detection, learning by confusion and Gaussian-process
active sampling, and an autonomous search that couples a differentiable
solver to an autoencoder latent space with a pathfinder update and trail
repulsion. Suite 2 runs the autonomous search on the Chern-50 space and
compares sampling arms under a fixed evaluation budget.

Three geometric issues are audited directly. A mesh with an even number of
points per direction is blind to the highest harmonic (Nyquist), so grids go
from 32 to 33 points per direction. The quantum geometric tensor is used in
a discrete, SO(3)-invariant form, so latent-space shifts under rotations of
the Bloch vector are measured separately for raw textures and for the tensor
itself. Chern numbers are computed exactly through a Chebyshev expansion and
checked against the Fukui-Hatsugai-Suzuki lattice algorithm.

## Repository layout

- `code/` Python package `mlpd` (Ising chain, Chern models, baselines,
  autonomous search), the Suite 1 runner `run_local.py`, the Suite 2 runner
  `run_chern50.py`, the causal-control runner `run_nyquist_control.py`,
  the paper figure builder `run_figures.py`, the slide figure builder
  `run_slide_figures.py`, requirements, and the verification script
  `test_mlpd.py`.
- `hpc/` Slurm scripts for IASBS HPC: Suite 1, the Suite 2 array job, the
  causal Nyquist controls (`run_nyq_ctrl.slurm`), the reference runs, and a
  single-node benchmark.
- `data/` Run outputs. Runners write paired `.npz` and `.json` files and skip
  existing outputs unless `--force` is passed. One exception is
  `qgt_tune_seed999_budget30000.json`, a metadata-only held-out `eta` sweep
  (`best_eta: 0.2`, `budget: 30000`, `seed: 999`, `etas: [0.05, 0.1, 0.2]`)
  with no paired `.npz` file.
- `paper/` Paper source and figures, including `paper/figures/fig1_roadmap.tex`.
- `slides/` Slide sources for the presentation. The `slides/figures/`
  directory holds 10 seminar PDFs `s04` to `s14` plus source-paper
  screenshots `paper_dawid2025.png` and `paper_zhou2026.png`.

## Quick verification

Install dependencies, then run the six invariant gates in `code/test_mlpd.py`:

```bash
python -m pip install -r code/requirements.txt
python code/test_mlpd.py
```

The gates check: (1) the Ising-chain Epstein state and adjoint against dense
PyTorch autodiff, with the projected-gradient bound
$|\partial_\alpha \mathcal{L}| \le \|(I-P_0)\nabla_\psi \mathcal{L}\|\sqrt{g_{\alpha\alpha}}$;
(2) exact against FHS Chern numbers on the two-harmonic slice; (3) exact
against FHS(512) values on sampled Chern-50 points, plus the single-harmonic
$\pm n^2$ constructions and a mass-only case; (4) the Nyquist blind spot,
where the highest-harmonic gradient vanishes at $N=32$ and is restored at
$N=33$; (5) SO(3) invariance of the discrete quantum geometric tensor; and
(6) the NumPy vector-Jacobian products and autoencoder gradients against
PyTorch autodiff. A short smoke search runs after the gates. The script
prints `ALL GATES PASSED` and exits non-zero on the first failure.

## Reproducing the suites on IASBS HPC

Suite 1 (experiments 1a, 1b, 1c run concurrently):

```bash
sbatch hpc/run_suite1.slurm
```

Suite 2 (30-task array: six arms `random`, `baseline_32`, `nyquist_33`,
`qgt_33`, `hybrid_33`, `recon_33` at seeds 0 to 4), plus the `ref1m` and
`fhs_conv` reference checks and the single-node benchmark:

```bash
sbatch hpc/run_chern50_array.slurm
sbatch hpc/run_nyq_ctrl.slurm
sbatch hpc/run_fhs_ref.slurm
sbatch hpc/bench_single_node.slurm
```

The array script accepts `BUDGET` and `QGT_ETA` environment overrides. Suite 1
can also run locally with `python code/run_local.py --out-dir data --only all`
(add `--force` to overwrite existing outputs).

All 30 production runs (6 arms × 5 seeds) and the 4 causal-control runs
(2 arms × 2 seeds) at $3\times10^5$ queries completed on IASBS HPC. Values
below are aggregated directly from `data/*.json`.

### Suite 1 (local benchmark)

| Experiment | Key verified result |
| --- | --- |
| 1a TFIM Epstein-QGT | Peak $g_{gg}$: $1.70\rightarrow6.17$ for $L=6\ldots14$ ($\sqrt{g_{gg}}$: $1.30\rightarrow2.48$), 0 NaNs at every $L$; parity matrix element $\le6.4\times10^{-13}$ over all $L$ ($9.6\times10^{-14}$ at $L=12$); all three autonomous trajectories cross $g_c=-1$ |
| 1b Review benchmark | TFIM $g_c^{\mathrm{est}}=-0.882\pm0.118$; QWZ trained at $\alpha=0$: $0\%$ accuracy on unseen $\lvert C\rvert=3$; PCA ARI $0.69$ (TFIM) / $0.32$ (QWZ); Diffusion Maps ARI $0.58$ / $0.39$; AE anomaly AUROC $=1.00$; Learning-by-Confusion peak $g=-0.70$, prediction peak $g=-0.777$; GP active: $5/5$ QWZ sectors in 120 label-free queries; autonomous: $5/5$ sectors from one trivial point |
| 1c Symmetry / singularity | TRIM $(\pi,\pi)$ log-log slope $-0.960$ at $N=32$ vs $\approx0$ at $N=33$ (off-TRIM flat at both); $R_z(\pi)$ latent shift $1.457$ for raw $\hat{\mathbf{d}}$ vs exactly $0.0$ for the discrete QGT |
| FHS convergence | Agreement with exact Chebyshev $C$: $36.8\%$ ($96^2$), $71.8\%$ ($192^2$), $91.0\%$ ($384^2$), $97.8\%$ ($768^2$, $166.4\,\mathrm{ms}$); exact labeling $0.27\,\mathrm{ms}$ |
| Reference census | $10^6$ draws: $152$ distinct Chern sectors in $323\,\mathrm{s}$ (seed 12345) |

### Suite 2 (Chern-50, $3\times10^5$ queries)

| Arm ($n$) | Median sectors [range] | Union | $C$ range | $\mathrm{RMS}_{16}$ | Mean wall | Rare sectors $p<10^{-5}$ (of 35) | Never in $10^6$ census (per run) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `random` ($n=5$) | $139.0$ $[136,141]$ | $159$ | $[-87,94]$ | --- | $92\,\mathrm{s}$ | $18.2$ ($52\%$) | $4.0$ |
| `baseline_32` ($N=32$) | $185.0$ $[169,193]$ | $226$ | $[-151,147]$ | $0.282$ (final $0.364$) | $1021\,\mathrm{s}$ | $32.0$ ($91\%$, $1.8\times$) | $34.0$ ($8.5\times$) |
| `nyquist_33` | $132.0$ $[124,139]$ | $155$ | $[-101,93]$ | $0.200$ | $1175\,\mathrm{s}$ | $13.6$ ($39\%$) | $3.0$ |
| `qgt_33` ($\eta=0.20$ held-out) | $109.0$ $[105,118]$ | $130$ | $[-68,65]$ | $0.172$ | $810\,\mathrm{s}$ | $4.0$ ($11\%$) | $0.0$ |
| `hybrid_33` (label-free) | $132.0$ $[123,147]$ | $158$ | $[-80,98]$ | $0.195$ | $1291\,\mathrm{s}$ | $14.6$ ($42\%$) | $2.4$ |
| `recon_33` | $136.0$ $[126,140]$ | $156$ | $[-92,109]$ | $0.198$ | $963\,\mathrm{s}$ | $15.4$ ($44\%$) | $3.2$ |

### Causal Nyquist controls ($n=2$ each, nod03)

| Control | Sectors (median) | $C$ range | $\mathrm{RMS}_{16}$ | Wall | Verdict |
| --- | --- | --- | --- | --- | --- |
| `ctrl_even_34` (even $N=34$) | $133, 145$ ($139.0$) | $[-89,96]$ | $0.200$ | $259\,\mathrm{s}$ | TRIM $(\pi,\pi)$ retained yet no surge: TRIM ruled out |
| `ctrl_frozen16_32` ($N=32$, $(a_{16},b_{16})\equiv0$) | $133, 131$ ($132.0$) | $[-95,81]$ | $0.000$ | $239\,\mathrm{s}$ | Matches `nyquist_33`: the $N=32$ blind spot $\times$ Adam pumping creates the $+46$ to $+53$ surge |

The QGT arm trades exact $R_z(\pi)$ invariance ($0.0$ vs $1.457$ for
$\hat{\mathbf{d}}$) against finite-mesh $F_{12}\pmod{2\pi}$ branch-cut
wrapping at high harmonics ($109.0$ vs $132.0$ sectors).

HPC scaling (10k queries on nod10): $n=1$: $36\,\mathrm{s}$, $n=4$:
$12\,\mathrm{s}$, $n=8$: $21\,\mathrm{s}$, $n=16$: $48\,\mathrm{s}$. Total:
30 production seeds + 4 controls $\approx7.6$ CPU-hours across
nod01/03/06/07/08/09/10 in $\approx25$ min wall-clock.

## Rebuilding figures, paper, and slides

Figure PDFs are generated with Python from the `code/` directory. The
defaults of `run_figures.py` are `../results` and `./figures`, so pass the
data and output directories explicitly:

```bash
cd code
python run_figures.py --data-dir ../data --out-dir ../paper/figures
python run_slide_figures.py --data-dir ../data --out-dir ../slides/figures
```

The roadmap figure, the paper, and the slides are LaTeX sources built with
`latexrun` and LuaLaTeX:

```bash
cd paper/figures
latexrun --latex-cmd=lualatex -o fig1_roadmap.pdf fig1_roadmap.tex
cd ../..
cd paper
latexrun --latex-cmd=lualatex -o main.pdf main.tex
cd ../slides
latexrun --latex-cmd=lualatex -o slides.pdf slides.tex
```

Intermediate files go to a `latex.out/` directory and can be removed after a
build.

## Source references

- Course notes: `03_geometric_v4.pdf` (geometric framework used throughout).
- Dawid et al., arXiv:2204.04198.
- Zhou et al., arXiv:2609.33802.
