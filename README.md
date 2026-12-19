# Fault-Tolerant Thruster Allocation for Over-Actuated ASVs (IF2123)

> **Course:** IF2123 Aljabar Linier dan Geometri — Semester I 2026/2027, Institut Teknologi Bandung (ITB)  
> **Paper:** *Fault-Tolerant Thruster Allocation for Over-Actuated Autonomous Surface Vehicles Using Singular Value Decomposition, Moore–Penrose Pseudoinverse, and Null-Space Redistribution*

This repository contains the IEEE paper and interactive 3-DOF simulation testbed for analyzing thruster control allocation on a 4-thruster X-configuration Autonomous Surface Vehicle (ASV). It applies **Singular Value Decomposition (SVD)**, the **Moore–Penrose pseudoinverse**, **matrix determinants & rank**, and **null-space redistribution (RPICA)** to solve geometric conditioning, thrust saturation, and mid-mission actuator failures.

---

## Repository Structure

```text
.
├── docs/
│   ├── paper.tex              # IEEEtran LaTeX source for the IF2123 paper
│   ├── paper.pdf              # Compiled final paper (PDF)
│   └── *.png                  # Exported experiment figures & signature assets
├── program/
│   ├── asv_engine.py          # Core NumPy math engine, allocators, & 3-DOF Fossen RK4 simulator
│   ├── app.py                 # FastAPI server exposing live simulation & experiment endpoints
│   ├── requirements.txt       # Python dependencies
│   └── static/
│       └── index.html         # Interactive HTML5 Canvas + Plotly.js web lab
└── README.md
```

---

## Key Features

* **Live 3-DOF ASV Simulator:** Real-time Fossen hydrodynamic simulation integrated via 4th-order Runge–Kutta (RK4) with click-to-navigate waypoints, live thrust vector visualization, and dynamic inspection of the effective configuration matrix $B_{\text{eff}} = BE$, singular values $\sigma_i$, rank, and condition number $\kappa(B)$.
* **Four Linear-Algebraic Allocators:**
  * `normal_eq` — Classical normal-equation inversion $B^T(BB^T)^{-1}\boldsymbol{\tau}$ with naive clipping.
  * `svd_clip` — Truncated SVD weighted Moore–Penrose pseudoinverse with naive clipping.
  * `nullspace` — Exact 1-DOF null-space feasibility shifting along $\mathbf{v}_4 = \frac{1}{2}[1, 1, -1, -1]^T \in \mathcal{N}(B)$.
  * `rpica` — Iterative Redistributed Pseudoinverse Control Allocation via truncated SVD.
* **Interactive Fault Injection:** Toggle partial thruster degradation or total failure ($e_i \in [0, 1]$) mid-mission, switch fault-aware reconfiguration on/off, and sweep mounting azimuth angles $\alpha \in [10^\circ, 80^\circ]$.
* **Reproducible Paper Experiments:** Built-in buttons for all four experiments in Section IV of the paper with interactive Plotly charts (PNG export) and CSV data download.

---

## Summary of Experimental Results

| Experiment | Scope | Key Finding |
| :--- | :--- | :--- |
| **1. Angle Sweep** | $\alpha \in [5^\circ, 85^\circ]$ (healthy & 1-fault) | $\alpha = 45^\circ$ minimizes $\kappa(B) = 1.25$ and maximizes faulted $\|\det(B_{-2})\| = 1.1314$; SVD cuts `float32` error up to $10.6\times$ vs. normal equations near singularities. |
| **2. Saturation Stress Test** | 500 3-DOF wrenches ($\alpha = 45^\circ$) | RPICA reduces mean wrench error by **19.3%** (14.16 N $\rightarrow$ 11.43 N), cuts force-direction distortion by **41.4%**, and raises exact zero-error allocation from **30.8%** to **46.8%**. |
| **3. Fault Missions** | 60 s square path ($T_2=0$ @ 15 s, $T_3=0$ @ 40 s) | Fault-aware reconfiguration reduces single-fault CTE RMSE by **84.3%** (2.76 m $\rightarrow$ 0.43 m). Under rank-2 dual failure, normal equations hit **400** singular failures while truncated SVD incurs **0** failures (0.56 m CTE RMSE). |
| **4. Latency Benchmark** | 5,000 randomized calls (Python/NumPy) | Mean latency $41.03\text{--}211.77~\mu\text{s}$; p99 $\le 419.61~\mu\text{s}$ ($>2.3\text{ kHz}$ loop rate). |

---

## Quick Start (Running the Simulator)

### Prerequisites
* Python 3.10+
* Internet access in the browser (for Tailwind CSS and Plotly.js CDNs)

### 1. Setup Environment & Install Dependencies
```bash
cd program
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Local Web App
Run `uvicorn` from inside the `program/` directory so it resolves `static/index.html` properly:
```bash
uvicorn app:app --reload
```
Open **`http://127.0.0.1:8000`** in your browser.

### 3. Quick CLI Verification (Optional)
To verify all four experiments directly in the terminal without opening the browser:
```bash
cd program
source .venv/bin/activate
python3 -c "import asv_engine as e; print('Exp1:', len(e.run_experiment_1_angle_sweep()), 'angles'); print('Exp2:', e.run_experiment_2_saturation()['summary'][3]); print('Exp3:', e.run_experiment_3_mission()['metrics']); print('Exp4:', e.run_experiment_4_benchmark(500))"
```

---

## FastAPI Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive web simulator (`static/index.html`) |
| `POST` | `/api/live-step` | Advances the 3-DOF RK4 ASV simulation by one timestep |
| `GET` | `/api/exp1-angles` | Runs Experiment 1 (mounting angle $\alpha$ & numerical stability sweep) |
| `GET` | `/api/exp2-saturation` | Runs Experiment 2 (500-wrench saturation stress test) |
| `POST` | `/api/exp3-mission` | Runs Experiment 3 (60 s closed-loop mission under cascading faults) |
| `GET` | `/api/exp4-benchmark` | Runs Experiment 4 (5,000-call latency benchmark) |

---

## Compiling the Paper (`docs/`)

To recompile the PDF from LaTeX on Ubuntu/Linux:

```bash
# Install required TeX Live packages (if not already installed)
sudo apt update
sudo apt install -y texlive-latex-recommended texlive-latex-extra texlive-publishers texlive-science

# Compile twice to resolve cross-references and citations
cd docs
pdflatex paper.tex
pdflatex paper.tex
```

---

## References

1. T. A. Johansen and T. I. Fossen, "Control allocation—A survey," *Automatica*, vol. 49, no. 5, pp. 1087–1103, May 2013.
2. T. I. Fossen, *Handbook of Marine Craft Hydrodynamics and Motion Control*, 2nd ed. Hoboken, NJ, USA: John Wiley & Sons, 2021.
3. G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed. Baltimore, MD, USA: Johns Hopkins University Press, 2013.
4. K. A. Bordignon, "Constrained control allocation for systems with redundant control effectors," Ph.D. dissertation, Virginia Tech, Blacksburg, VA, USA, 1996.
5. H. Anton and C. Rorres, *Elementary Linear Algebra: Applications Version*, 11th ed. Hoboken, NJ, USA: John Wiley & Sons, 2013.

---

## Author

* **Raffi Fauzi Hermawan** — 13525054  
  Informatics Engineering, School of Electrical Engineering and Informatics (STEI), Institut Teknologi Bandung
