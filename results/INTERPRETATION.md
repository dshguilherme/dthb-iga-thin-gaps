# Experimental Verification & Honest Interpretation (E1–E7)

Generated from `/home/guilherme/work/dthb-iga/sim/experiments.py` against exact saved JSON outputs in `/home/guilherme/work/dthb-iga/results/e1.json`–`e7.json` (plus `7/7` passing invariant unit tests in `sim/tests/test_dthb_math.py`).

---

## 1. What Works Cleanly (Core Hypotheses Confirmed)

1. **Zero cross-gap force leakage down to zero-thickness slits (E1):**
   Across $\delta_{\mathrm{gap}}/h \in \{0.30, 10^{-1}, 10^{-2}, 10^{-4}, 10^{-6}, 10^{-9}, 0\}$, Exact $G_\ell$ diversification maintains cross-plate $L^2$ leakage $= 0$ (`112` DOFs, $\kappa \in [4.18\times 10^5, 5.42\times 10^5]$). At $0.30h > 2h/8$, $8\times 8$ Voxel-Split resolves the gap ($0$ leakage, `112` DOFs, $\kappa = 4.77\times 10^5$); once $\delta_{\mathrm{gap}}/h \le 0.10 < 2h/8$, Voxel-Split merges the plates with $6.91\times 10^{-1}$ leakage (`70` DOFs), while Standard Immersed leaks $9.94\times 10^{-1}$–$9.96\times 10^{-1}$ across the entire sweep.

2. **Branch-independent multilevel D-THB adaptivity & TTS falsification (E2):**
   On $[0,2]\times[0,1]$ ($4\times 3$ base grid, $h_0 = 1/3$, off-dyadic slit at $y_{\mathrm{mid}} = 0.47$ so cells straddle the gap across all $L=3$ levels), $L=0\dots 3$ D-THB with local active Nitsche and face-ghost scaling ($h_v, h_F$) refining only Plate $A$'s localized Gaussian feature uses **$200$ DOFs** compared with **$215$ DOFs** for full-cell spatial THB (saving $15$ unrequested Plate $B$ DOFs inside shared background cells). Plate $A$ achieves $L^2 = 2.21\times 10^{-3}$, $H^1 = 1.89\times 10^{-2}$; unrefined Plate $B$ preserves quadratic exactness at $L^2 = 5.80\times 10^{-15}$, $H^1 = 8.58\times 10^{-14}$; global partition-of-unity error is $8.88\times 10^{-16}$. Directly on this $(p=2, L=3)$ E2 setup, Truncate-then-Split (TTS) collapses Plate $B$ partition of unity down to **$0.836$** when unrequested fine DOFs are dropped; on the Remark 3.5 $p=1$ benchmarks, TTS produces **$3$ spurious solid-wall splits** ($L=2$) and **$0.857$** minimum PoU ($L=1$).

3. **Gap-uniform optimal $L^2$ and $H^1$ convergence for $p=1,2,3$ with full-face $j=1\dots p$ ghost penalty (E3):**
   With distinct manufactured fields $u_A \neq u_B$ on opposite sides of an off-grid cut $y_{\mathrm{cut}}=0.53$, full-face $E_\ell$-ghost stabilized diversification (integrating elementwise polynomial continuations up to $j = \min(p, 3)$ over the full grid face $F$) recovers full optimal asymptotic rates ($h=1/8 \to 1/16$) uniformly across $\delta_{\mathrm{gap}} \in \{10^{-2}h, 10^{-6}h, 0\}$:
   - $p=1$: $L^2$ rate $1.90$, $H^1$ rate $0.95$;
   - $p=2$: $L^2$ rate $3.15$, $H^1$ rate $2.05$;
   - $p=3$: $L^2$ rate $4.34$–$4.36$, $H^1$ rate $3.12$–$3.13$ (genuine active $j=3$ third-derivative stabilization).

4. **Slit-tip adaptive D-THB convergence (E4):**
   For the slit-tip singularity $u(r,\theta) = r^{1/2}\sin(\theta/2)$, tip-graded D-THB ($L=0\dots 4$) lowers $H^1$ error from $0.479$ ($40$ DOFs) to $0.144$ using only **$96$ DOFs** vs.\ uniform $24\times 24$ refinement ($H^1 = 0.189$ at **$700$ DOFs**, DOF rate $0.29$). Notice that the observed final-step tip-only slope ($-1.49$ vs.\ $N_{\mathrm{DOF}}$) is a **transient pre-asymptotic regime**: tightening only near the tip adds $+14$ DOFs per level while reducing the dominant singular error before the coarse $4\times 4$ bulk error saturates; the asymptotic 2D quadratic algebraic rate ceiling is $-p/d = -1.00$.

5. **Small-cut conditioning stabilization under root reachability (E5a):**
   Using AgFEM threshold $\eta_0 = 0.25$ as rightmost cut fraction shrinks across $\epsilon \in \{0.5, 10^{-1}, 10^{-2}, 10^{-4}, 10^{-6}\}$, unstabilized Nitsche conditioning diverges from $4.65\times 10^3$ to $1.98\times 10^{17}$, whereas full-face $E_\ell$-ghost caps $\kappa \le 4.85\times 10^3$ ($H^1 = 1.57\times 10^{-2}$) and $G_\ell$-AgFEM caps $\kappa \le 8.78\times 10^2$ ($H^1 = 1.56\times 10^{-2}$). Computing polynomial reproduction coefficients strictly from 1D ambient Greville collocation lifted through $E^T P = C_{\mathrm{fine}}$ eliminates cut-cell conditioning from extension assembly.

6. **Single-level discrete de Rham cohomology & exactness bridge (E6):**
   The diversified $p=1$ cochain complex achieves $\|D^1 D^0\|_\infty \le 4.44\times 10^{-16}$, matching exact Betti numbers $(b_0,b_1) = (1,1)$ on a closed $5\times 5$ ring and $(1,0)$ on a $\delta_{\mathrm{gap}} = 10^{-4}h$ slit C-ring (where standard B-splines fail with $(1,1)$).

7. **3D $p=2$ off-dyadic branch-independent elasticity (E7):**
   On two stacked 3D plates discretized with $C^1$ quadratic splines ($p=2$, $4\times 1\times 1$ base grid) cut at off-dyadic $z_{\mathrm{mid}} = 0.23$ across $\delta_{\mathrm{gap}} \in \{10^{-6}h_0, 0\}$, refining Plate $A$ to $L=1$ while holding Plate $B$ at $L=0$ inside shared hexahedra saves **$25.0\%$ DOFs** ($414$ vs.\ $552$), with partition-of-unity error $5.55\times 10^{-16}$ and cross-gap leakage $0$.

---

## 2. Nuances, Failure Modes, and Scope Boundaries (Honest Accounting)

1. **Thin-wall regime ($t/h \le 1$) and full-face ghost scaling vs. CMR conditioning (E5b):**
   On a plane-strain cantilever of length $\ell_b = 1.0$ and thickness $t$ centered at $y_c=0.20$ inside $h_y=0.125$ ($12\times 4$ mesh, zero uncut cells for $t/h \le 1$, AgFEM $\eta_0 = 0.65$):
   - At $t/h = 1.0$, although `n_uncut == 0`, thick cut cells ($\ge 0.65 |K|$) still yield valid roots (`0.54%` tip error).
   - At $t/h = 0.50$ and $0.25$, AgFEM with $\eta_0 = 0.65$ fails completely (**`No root`**).
   - Full-face $E_\ell$-ghost penalty avoids cross-gap leakage while inducing **progressive bending stiffening**: tip error rises across $t/h = 2.0 \to 1.0 \to 0.50 \to 0.25$ as $1.11\% \to 1.63\% \to 3.54\% \to 12.59\%$. Note why excess error scales cleanly by $\sim 3.9\times$ from $t/h=0.50$ to $0.25$ rather than blowing up identically to $t^{-3}$: at $h/\ell_b = 1/12$, the $(h/\ell_b)^2(h/t)^3$ full-face penalty ratio transitions from shear/curvature pre-asymptotics toward asymptotic cubic growth as $t/h \to 0$.
   - Relaxed Chu--Martin--Reif (CMR) local extension ($\eta_{\mathrm{thresh}} = \min(0.15, 0.35\,t/h)$) preserves **$0.26\%$–$0.46\%$** tip accuracy down to $t/h = 0.25$, with condition number growing from $1.55\times 10^6$ ($t/h=2.0$) to $2.04\times 10^7$ ($t/h=0.50$) and $8.42\times 10^7$ ($t/h=0.25$) — matching the continuum bending + transverse thickness scaling $\kappa \propto (\ell_b/t)^2(\ell_b/h)^2 + (h/t)^{2p-2} \propto t^{-2}$ (`4.13x` jump on halving $t/h$ for $p=2$).

2. **Unpreconditioned multilevel conditioning in E2:**
   Using local active scaling ($h_v, h_F$) on Nitsche and ghost boundaries cuts `D-THB (branch)` conditioning from $1.93\times 10^7$ down to $2.04\times 10^6$ ($L=3$, $h_{\min}=1/24$). Even so, without diagonal/BPX preconditioning across refinement levels, multilevel $\kappa(A)$ still exceeds the $\mathcal{O}(h^{-2})$ single-level bound ($h_{\min}^{-2} = 576$).

3. **Sub-cell topological features invisible to face traces (E6 boundary):**
   On a $2\times 2$ grid over $(-1,1)^2$ with a centered circular hole of radius $r=0.05$ wholly inside the central region without severing any interior cell face, both Standard and Diversified $p=1$ complexes return $(b_0,b_1) = (1,0) \neq (1,1)$. Topological accuracy requires scale separation ($h_\ell \lesssim L_{\mathrm{loop}}$).

4. **Curved 3D NURBS B-rep scope:**
   `sim/` verifies exact polygonal/polyhedral/slit Boolean operations (`exact_graph.py`). Extending to trimmed CAD NURBS surfaces requires certified surface-cell curve tracing within declared tolerance $\tau_{\mathrm{geom}}$.
