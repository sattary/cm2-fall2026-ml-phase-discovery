# Quantum Geometry of Autonomous Phase Discovery

IASBS Condensed Matter Physics 2, Fall 2026. Reza Sattary.

[Paper (PDF)](paper/main.pdf) | [Slides (PDF)](slides/slides.pdf)

![Overview of the study linking the two lattice models, four methods, the Epstein bound, and the 50-parameter Chern search](paper/figures/fig1_roadmap.png)

I compare four generations of machine-learning phase mapping on the 1D transverse-field Ising chain and a 2D Qi-Wu-Zhang Chern insulator. With the Epstein identity from Lecture 3, I bound differentiable search gradients by the fidelity susceptibility. On a 50-parameter Chern model, an even momentum grid hits the Nyquist limit of the highest harmonic and inflates the sector count through Adam updates; a discrete quantum geometric tensor removes rotational drift, though Berry-flux wrapping lowers its high-Chern reach.

## Figures

### Four-generation comparison (1D TFIM and 2D QWZ)

![Comparison of the four methods on the 1D TFIM chain and 2D QWZ slice](paper/figures/fig2_review_benchmark.png)

### Epstein gradient bound and Dirac crossings

![Tests of the Epstein bound on the TFIM and QWZ models](paper/figures/fig3_epstein_qgt.png)

### Fifty-parameter Chern search and Nyquist controls

![Fifty-parameter Chern search, rare-sector recovery, FHS convergence, and orbital-rotation shift](paper/figures/fig4_chern50_hpc.png)

## Main numbers (Chern-50, 3 x 10^5 evaluations per run)

| Run | Seeds | Median sectors | C range | RMS_16 | Rare p < 10^-5 |
| --- | ---: | ---: | --- | ---: | ---: |
| Random on S^49 | 5 | 139.0 | [-87, 94] | - | 18.2 / 35 |
| Even 32 x 32 | 5 | 185.0 | [-151, 147] | 0.282 | 32.0 / 35 |
| Odd 33 x 33 | 5 | 132.0 | [-101, 93] | 0.200 | 13.6 / 35 |
| Discrete QGT (33 x 33) | 5 | 109.0 | [-68, 65] | 0.172 | 4.0 / 35 |
| Control: even 34 x 34 | 2 | 139.0 | [-89, 96] | 0.200 | - |
| Control: 32 x 32, a_16 = b_16 = 0 | 2 | 132.0 | [-95, 81] | 0.000 | - |

Reference census (10^6 isotropic draws): 152 Chern sectors, C in [-87, 90].

## Quick start

```bash
python -m pip install -r code/requirements.txt
python code/test_mlpd.py
```

`code/test_mlpd.py` runs six checks against PyTorch autodiff and lattice Chern labels and exits 0 with `ALL GATES PASSED`.

Rebuild figures from `data/`:

```bash
cd code
python run_figures.py --data-dir ../data --out-dir ../paper/figures --force
python run_slide_figures.py --data-dir ../data --out-dir ../slides/figures
```

Build the paper and slides with `latexrun` and LuaLaTeX (`latexrun --latex-cmd=lualatex -o main.pdf main.tex` in `paper/`, and the same for `slides.tex` in `slides/`). Slurm scripts for regenerating `data/` live in `hpc/`.

## Repository layout

- `code/` Python package `mlpd`, experiment runners, figure scripts, and `test_mlpd.py`.
- `data/` Saved `.npz` and `.json` run outputs, plus `qgt_tune_seed999_budget30000.json` (step-size check, no `.npz`).
- `hpc/` Slurm scripts for Suite 1, Suite 2, and the Nyquist controls.
- `paper/` Report source (`main.tex`), compiled PDF, and figure PDFs and PNGs.
- `slides/` Beamer source (`slides.tex`), compiled PDF, and slide figures.

## References

- Course notes: `03_geometric_v4.pdf` (Lecture 3, IASBS CM2, Fall 2026).
- A. Dawid et al., arXiv:2204.04198 (2025).
- S. Zhou et al., arXiv:2609.33802 (2026).
