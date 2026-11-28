"""Run all Paper 1 / Paper 2 bridge experiments (E1-E7) and generate macros, tables, and figures."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .de_rham_preview import build_diversified_derham_2d
from .dthb import build_dthb_2d, build_dthb_3d, build_tts_space_2d
from .exact_graph import (
    Domain2D,
    build_box_poset_3d,
    build_exact_graph_2d,
    build_graph_poset_2d,
    build_voxel_graph_2d,
    GraphPoset2D,
)
from .stabilization import (
    BoundarySegment2D,
    apply_vector_extension,
    assemble_elasticity_2d,
    assemble_elasticity_3d,
    assemble_ghost_penalty_2d,
    assemble_poisson_2d,
    build_agfem_extension_2d,
    build_cmr_extension_2d,
    eval_field_errors_2d,
    solve_linear_system,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
GEN_DIR = ROOT / "paper1" / "generated"
TABLES_DIR = GEN_DIR / "tables"
FIGS_DIR = GEN_DIR / "figs"

# Okabe-Ito palette
OI_BLUE = "#0072B2"
OI_ORANGE = "#E69F00"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_PURPLE = "#CC79A7"

_VIZ_DATA: Dict = {}


def _eval_2d_sample_grid(space, u_vec: np.ndarray, xs: np.ndarray, ys: np.ndarray, side: str, y_split: float, n_comp: int = 1):
    """Evaluate scalar or vector solution field on a grid strictly restricted to one side of y_split."""
    gl = space.poset.levels[-1]
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    Z = np.full(X.shape + ((n_comp,) if n_comp > 1 else ()), np.nan, dtype=float)
    for r_i in range(X.shape[0]):
        for c_j in range(X.shape[1]):
            px, py = float(X[r_i, c_j]), float(Y[r_i, c_j])
            best_vid = None
            for v in gl.vertices:
                ym = float(np.mean(v.quad_pts[:, 1]))
                if side == "A" and ym >= y_split:
                    continue
                if side == "B" and ym <= y_split:
                    continue
                x0, x1, y0, y1 = v.box
                if x0 - 1e-12 <= px <= x1 + 1e-12 and y0 - 1e-12 <= py <= y1 + 1e-12:
                    best_vid = v.vid
                    break
            if best_vid is not None:
                ids, [N] = space.eval_on_vertex(best_vid, np.array([[px, py]]), max_deriv=0)
                if len(ids) > 0:
                    if n_comp == 1:
                        Z[r_i, c_j] = float((N @ u_vec[ids])[0])
                    else:
                        for cp in range(n_comp):
                            Z[r_i, c_j, cp] = float((N @ u_vec[n_comp * ids + cp])[0])
    return X, Y, Z


def _clamp_segs_2d(gl, x_clamp: float = 0.0, g_val=(0.0, 0.0)) -> List[BoundarySegment2D]:
    segs = []
    for v in gl.vertices:
        for poly in v.polys:
            for k in range(len(poly)):
                p0, p1 = poly[k], poly[(k + 1) % len(poly)]
                if abs(p0[0] - x_clamp) < 1e-11 and abs(p1[0] - x_clamp) < 1e-11:
                    segs.append(
                        BoundarySegment2D(
                            vid_L=v.vid,
                            p0=p0,
                            p1=p1,
                            normal=(-1.0, 0.0),
                            g_fn=lambda pts, gv=g_val: np.tile(np.asarray(gv, dtype=float), (len(pts), 1)),
                        )
                    )
    return segs


def _outer_boundary_segs_2d(gl, bbox, u_fn_per_vertex) -> List[BoundarySegment2D]:
    x0, x1, y0, y1 = bbox
    segs = []
    for v in gl.vertices:
        for poly in v.polys:
            for k in range(len(poly)):
                p0, p1 = poly[k], poly[(k + 1) % len(poly)]
                normal = None
                if abs(p0[0] - x0) < 1e-11 and abs(p1[0] - x0) < 1e-11:
                    normal = (-1.0, 0.0)
                elif abs(p0[0] - x1) < 1e-11 and abs(p1[0] - x1) < 1e-11:
                    normal = (1.0, 0.0)
                elif abs(p0[1] - y0) < 1e-11 and abs(p1[1] - y0) < 1e-11:
                    normal = (0.0, -1.0)
                elif abs(p0[1] - y1) < 1e-11 and abs(p1[1] - y1) < 1e-11:
                    normal = (0.0, 1.0)
                if normal is not None and math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 1e-13:
                    segs.append(
                        BoundarySegment2D(
                            vid_L=v.vid,
                            p0=p0,
                            p1=p1,
                            normal=normal,
                            g_fn=lambda pts, vid=v.vid: u_fn_per_vertex(vid, pts),
                        )
                    )
    return segs


def _plate_l2_norms(space, u_vec: np.ndarray, y_split: float) -> Tuple[float, float]:
    na = nb = 0.0
    for v in space.poset.levels[-1].vertices:
        ids, [N] = space.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        ux = N @ u_vec[2 * ids]
        uy = N @ u_vec[2 * ids + 1]
        val = float(np.sum(v.quad_wts * (ux ** 2 + uy ** 2)))
        ym = float(np.mean(v.quad_pts[:, 1]))
        if ym < y_split:
            na += val
        else:
            nb += val
    return math.sqrt(na), math.sqrt(nb)


def run_e1() -> Dict:
    """E1: Gap-ratio decoupling sweep (2D elasticity, p=2)."""
    p = 2
    nx0, ny0 = 5, 3
    bbox = (0.0, 1.0, 0.0, 0.45)  # hy = 0.15; y = 0.225 sits cleanly inside cell row j=1!
    hy = 0.15
    y_mid = 0.225
    ratios = [0.30, 1e-1, 1e-2, 1e-4, 1e-6, 1e-9, 0.0]
    rows = []

    for r in ratios:
        gap = r * hy
        if gap > 0:
            dom = Domain2D.from_boxes(
                bbox=bbox,
                boxes=[(0.0, 1.0, 0.03, y_mid - 0.5 * gap), (0.0, 1.0, y_mid + 0.5 * gap, 0.42)],
            )
        else:
            dom = Domain2D.from_boxes(
                bbox=bbox,
                boxes=[(0.0, 1.0, 0.03, 0.42)],
                slits=[((0.0, y_mid), (1.0, y_mid))],
            )

        # 1. Exact G_l
        pos_ex = build_graph_poset_2d(dom, nx0, ny0, max_level=0, quad_order=6)
        sp_ex = build_dthb_2d(pos_ex, p, [range(len(pos_ex.levels[0].vertices))])
        segs_ex = _clamp_segs_2d(pos_ex.levels[0], x_clamp=0.0)
        A_ex, rhs_ex = assemble_elasticity_2d(
            sp_ex,
            body_fn=lambda pts: np.where(pts[:, 1:2] < y_mid, np.array([[0.0, -1.0]]), np.array([[0.0, 0.0]])),
            dirichlet_segs=segs_ex,
            E=100.0,
            nu=0.3,
        )
        G_ex = assemble_ghost_penalty_2d(sp_ex, gamma_g=0.02, n_comp=2, E_scale=100.0)
        u_ex, cond_ex = solve_linear_system(A_ex + G_ex, rhs_ex)
        ua_ex, ub_ex = _plate_l2_norms(sp_ex, u_ex, y_mid)
        leak_ex = ub_ex / max(1e-30, ua_ex)

        # 2. Standard Immersed (merge all vertices into single component per cell -> NO diversification!)
        # Build standard immersed on the exact same quadrature by merging tensor DOFs
        gl_ex = pos_ex.levels[0]
        # Construct standard non-diversified space via merged adjacency (force edges across gap)
        # Or assemble using a merged single-component graph for evaluation:
        # Cleanest: map all diversified dofs sharing the same tensor index to 1 DOF via constraint P!
        dl0 = sp_ex.levels[0]
        ten_ids = sorted(set(dl0.dof_tensor))
        tmap = {t: k for k, t in enumerate(ten_ids)}
        P_rows = list(range(sp_ex.n_dof))
        P_cols = [tmap[dl0.dof_tensor[sp_ex.active_local_dofs[g]]] for g in range(sp_ex.n_dof)]
        P_sc = sparse.csr_matrix((np.ones(sp_ex.n_dof), (P_rows, P_cols)), shape=(sp_ex.n_dof, len(ten_ids)))
        P_vec = apply_vector_extension(P_sc, 2)
        A_std = (P_vec.T @ (A_ex + G_ex) @ P_vec).tocsr()
        rhs_std = P_vec.T @ rhs_ex
        u_std_red, cond_std = solve_linear_system(A_std, rhs_std)
        u_std = P_vec @ u_std_red
        ua_std, ub_std = _plate_l2_norms(sp_ex, u_std, y_mid)
        leak_std = ub_std / max(1e-30, ua_std)

        # 3. Voxel (8x8)
        gvox = build_voxel_graph_2d(dom, nx0, ny0, level=0, voxels=8, quad_order=4)
        pos_vx = GraphPoset2D(levels=[gvox], pi=[], children_of=[])
        sp_vx = build_dthb_2d(pos_vx, p, [range(len(gvox.vertices))])
        # For voxel clamp boundary, sample along x=0 using active vertex y-intervals
        segs_vx = []
        for v in gvox.vertices:
            cx0, cx1, cy0, cy1 = v.box
            if abs(cx0) < 1e-11:
                # Sample y-range covered by v's quadrature points
                ymin, ymax = float(np.min(v.quad_pts[:, 1])), float(np.max(v.quad_pts[:, 1]))
                if ymax - ymin > 1e-12:
                    segs_vx.append(
                        BoundarySegment2D(
                            vid_L=v.vid,
                            p0=(0.0, max(0.03, ymin - 0.5 * (hy / 8))),
                            p1=(0.0, min(0.42, ymax + 0.5 * (hy / 8))),
                            normal=(-1.0, 0.0),
                            g_fn=lambda pts: np.zeros((len(pts), 2)),
                        )
                    )
        A_vx, rhs_vx = assemble_elasticity_2d(
            sp_vx,
            body_fn=lambda pts: np.where(pts[:, 1:2] < y_mid, np.array([[0.0, -1.0]]), np.array([[0.0, 0.0]])),
            dirichlet_segs=segs_vx,
            E=100.0,
            nu=0.3,
        )
        G_vx = assemble_ghost_penalty_2d(sp_vx, gamma_g=0.02, n_comp=2, E_scale=100.0)
        u_vx, cond_vx = solve_linear_system(A_vx + G_vx, rhs_vx)
        ua_vx, ub_vx = _plate_l2_norms(sp_vx, u_vx, y_mid)
        leak_vx = ub_vx / max(1e-30, ua_vx)

        if abs(r - 1e-6) < 1e-12:
            xs_v = np.linspace(0.0, 1.0, 25)
            ys_a = np.linspace(0.035, y_mid - 0.5 * gap - 0.005, 5)
            ys_b = np.linspace(y_mid + 0.5 * gap + 0.005, 0.415, 5)
            _VIZ_DATA["e1"] = {
                "std_A": _eval_2d_sample_grid(sp_ex, u_std, xs_v, ys_a, "A", y_mid, n_comp=2),
                "std_B": _eval_2d_sample_grid(sp_ex, u_std, xs_v, ys_b, "B", y_mid, n_comp=2),
                "vox_A": _eval_2d_sample_grid(sp_vx, u_vx, xs_v, ys_a, "A", y_mid, n_comp=2),
                "vox_B": _eval_2d_sample_grid(sp_vx, u_vx, xs_v, ys_b, "B", y_mid, n_comp=2),
                "ex_A": _eval_2d_sample_grid(sp_ex, u_ex, xs_v, ys_a, "A", y_mid, n_comp=2),
                "ex_B": _eval_2d_sample_grid(sp_ex, u_ex, xs_v, ys_b, "B", y_mid, n_comp=2),
            }

        rows.append({
            "gap_over_h": r,
            "dof_std": int(2 * len(ten_ids)),
            "leak_std": float(leak_std),
            "cond_std": float(cond_std),
            "dof_vox": int(2 * sp_vx.n_dof),
            "leak_vox": float(leak_vx),
            "cond_vox": float(cond_vx),
            "dof_exact": int(2 * sp_ex.n_dof),
            "leak_exact": float(leak_ex),
            "cond_exact": float(cond_ex),
        })
    return {"rows": rows}


def run_e2() -> Dict:
    """E2: Branch-independent L=0..3 D-THB vs. full-cell THB vs. Truncate-then-Split."""
    p = 2
    nx0, ny0 = 4, 3
    bbox = (0.0, 2.0, 0.0, 1.0)
    h0 = 1.0 / ny0
    gap = 1e-2 * h0
    # Irrational-to-dyadic slit position so background cells straddle y_mid across all levels 0..3
    y_mid = 0.47
    dom = Domain2D.from_boxes(
        bbox=bbox,
        boxes=[(0.0, 2.0, 0.0, y_mid - 0.5 * gap), (0.0, 2.0, y_mid + 0.5 * gap, 1.0)],
    )
    poset = build_graph_poset_2d(dom, nx0, ny0, max_level=3, quad_order=6)

    # Manufactured Poisson field: localized high-gradient feature on Plate A near (1.55, 0.22),
    # exact quadratic field on Plate B (so Plate B needs NO refinement!)
    def u_A(pts):
        x, y = pts[:, 0], pts[:, 1]
        return np.exp(-35.0 * ((x - 1.55) ** 2 + (y - 0.22) ** 2))

    def grad_A(pts):
        x, y = pts[:, 0], pts[:, 1]
        u = u_A(pts)
        return np.column_stack([-70.0 * (x - 1.55) * u, -70.0 * (y - 0.22) * u])

    def f_A(pts):
        x, y = pts[:, 0], pts[:, 1]
        u = u_A(pts)
        r2 = (x - 1.55) ** 2 + (y - 0.22) ** 2
        return -(4900.0 * r2 - 140.0) * u

    def u_B(pts):
        x, y = pts[:, 0], pts[:, 1]
        return 0.5 * x + 0.2 * y + 0.1 * x * y

    def grad_B(pts):
        x, y = pts[:, 0], pts[:, 1]
        return np.column_stack([0.5 + 0.1 * y, 0.2 + 0.1 * x])

    def f_B(pts):
        return np.zeros(len(pts), dtype=float)

    def u_exact_v(vid, pts):
        ym = float(np.mean(poset.levels[-1].vertices[vid].quad_pts[:, 1]))
        return (u_A(pts) if ym < y_mid else u_B(pts)).reshape(-1, 1)

    def u_exact_pts(pts):
        return np.where(pts[:, 1] < y_mid, u_A(pts), u_B(pts))

    def grad_exact_pts(pts):
        ga, gb = grad_A(pts), grad_B(pts)
        return np.where(pts[:, 1:2] < y_mid, ga, gb)

    def rhs_pts(pts):
        return np.where(pts[:, 1] < y_mid, f_A(pts), f_B(pts))

    # Build branch-independent U^l on Plate A only around (1.55, 0.22)
    U_branch = [list(range(len(poset.levels[0].vertices)))]
    radii = [0.95, 0.60, 0.35]
    for l in range(1, 4):
        prev = set(U_branch[-1])
        ul = []
        for v in poset.levels[l].vertices:
            if poset.pi[l - 1][v.vid] not in prev:
                continue
            cx = float(np.mean(v.quad_pts[:, 0]))
            cy = float(np.mean(v.quad_pts[:, 1]))
            if cy < y_mid and math.hypot(cx - 1.55, cy - 0.22) < radii[l - 1]:
                ul.append(v.vid)
        U_branch.append(ul)

    # Full-cell spatial THB (forced to include Plate B in shared background cells!)
    U_full = [list(range(len(poset.levels[0].vertices)))]
    for l in range(1, 4):
        prev = set(U_full[-1])
        cells_l = {poset.levels[l].vertices[vid].cell_ij for vid in U_branch[l]}
        # Also include Plate B sibling vertices in the same background cells
        ul = [v.vid for v in poset.levels[l].vertices if poset.pi[l - 1][v.vid] in prev and v.cell_ij in cells_l]
        U_full.append(ul)

    # Apply Nitsche Dirichlet BCs on all physical boundary faces (outer box + slit walls)
    segs = _outer_boundary_segs_2d(poset.levels[-1], bbox, u_exact_v)
    y_bot_wall = y_mid - 0.5 * gap
    y_top_wall = y_mid + 0.5 * gap
    for v in poset.levels[-1].vertices:
        for poly in v.polys:
            for k in range(len(poly)):
                p0, p1 = poly[k], poly[(k + 1) % len(poly)]
                if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-13:
                    continue
                if abs(p0[1] - y_bot_wall) < 1e-11 and abs(p1[1] - y_bot_wall) < 1e-11:
                    segs.append(BoundarySegment2D(v.vid, p0, p1, (0.0, 1.0), lambda pts: u_A(pts).reshape(-1, 1)))
                elif abs(p0[1] - y_top_wall) < 1e-11 and abs(p1[1] - y_top_wall) < 1e-11:
                    segs.append(BoundarySegment2D(v.vid, p0, p1, (0.0, -1.0), lambda pts: u_B(pts).reshape(-1, 1)))

    results_list = []
    for name, U_cur in [("D-THB (branch)", U_branch), ("D-THB (full-cell)", U_full)]:
        sp = build_dthb_2d(poset, p, U_cur)
        # Verify PoU error
        pou_err = 0.0
        for v in poset.levels[-1].vertices:
            _, [N] = sp.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
            pou_err = max(pou_err, float(np.max(np.abs(N.sum(axis=1) - 1.0))))
        A, rhs = assemble_poisson_2d(sp, rhs_pts, segs, gamma_n=25.0)
        G = assemble_ghost_penalty_2d(sp, gamma_g=0.01, n_comp=1)
        u, cond = solve_linear_system(A + G, rhs)
        l2_a, h1_a = eval_field_errors_2d(
            sp, u, u_exact_pts, grad_exact_pts, n_comp=1,
            vertex_filter=lambda vid: float(np.mean(poset.levels[-1].vertices[vid].quad_pts[:, 1])) < y_mid,
        )
        l2_b, h1_b = eval_field_errors_2d(
            sp, u, u_exact_pts, grad_exact_pts, n_comp=1,
            vertex_filter=lambda vid: float(np.mean(poset.levels[-1].vertices[vid].quad_pts[:, 1])) > y_mid,
        )
        results_list.append({
            "method": name,
            "n_dof": int(sp.n_dof),
            "pou_err": float(pou_err),
            "l2_A": float(l2_a),
            "h1_A": float(h1_a),
            "l2_B": float(l2_b),
            "h1_B": float(h1_b),
            "cond": float(cond),
        })
        if name == "D-THB (branch)":
            _VIZ_DATA["e2"] = {
                "poset": poset,
                "space": sp,
                "u": u,
                "U_sets": U_branch,
                "y_mid": y_mid,
            }

    # Truncate-then-Split comparison on L=3 background cells (including cross-branch PoU collapse on p=2, L=3)
    bg_sets = [[v.cell_ij for v in poset.levels[l].vertices if v.vid in set(U_branch[l])] for l in range(4)]
    bg_sets[0] = list({v.cell_ij for v in poset.levels[0].vertices})
    tts_sp, tts_diag = build_tts_space_2d(poset, p, bg_sets)
    div_L = tts_sp.levels[-1]
    drop_l3_b = []
    for r_i in range(tts_sp.n_dof):
        if tts_sp.active_levels[r_i] >= 1:
            cols = tts_sp.extraction.getrow(r_i).indices
            ys = [float(np.mean(poset.levels[-1].vertices[div_L.dof_verts[int(c)][0]].quad_pts[:, 1])) for c in cols]
            if all(y > y_mid for y in ys):
                drop_l3_b.append(r_i)
    keep_l3 = np.ones(tts_sp.n_dof, dtype=bool)
    keep_l3[drop_l3_b] = False
    tts_l3_min_pou_b = 1.0
    for v in poset.levels[-1].vertices:
        if float(np.mean(v.quad_pts[:, 1])) > y_mid:
            ids, [N] = tts_sp.eval_on_vertex(v.vid, v.quad_pts[:4], max_deriv=0)
            s = N[:, [keep_l3[int(i)] for i in ids]].sum(axis=1)
            tts_l3_min_pou_b = min(tts_l3_min_pou_b, float(np.min(s)))

    # Also measure p=1 Remark 3.5 counterexamples
    bg1_forced = list({v.cell_ij for v in poset.levels[1].vertices if float(np.mean(v.quad_pts[:, 1])) < y_mid})
    tts_f, _ = build_tts_space_2d(
        GraphPoset2D(levels=poset.levels[:2], pi=poset.pi[:1], children_of=poset.children_of[:1]),
        p=1,
        bg_cell_sets=[bg_sets[0], bg1_forced],
    )
    div1 = tts_f.levels[-1]
    drop_b = []
    for r_i in range(tts_f.n_dof):
        if tts_f.active_levels[r_i] == 1:
            cols = tts_f.extraction.getrow(r_i).indices
            ys = [float(np.mean(poset.levels[1].vertices[div1.dof_verts[int(c)][0]].quad_pts[:, 1])) for c in cols]
            if all(y > y_mid for y in ys):
                drop_b.append(r_i)
    keep = np.ones(tts_f.n_dof, dtype=bool)
    keep[drop_b] = False
    tts_min_pou_b = 1.0
    for v in poset.levels[1].vertices:
        if float(np.mean(v.quad_pts[:, 1])) > y_mid:
            ids, [N] = tts_f.eval_on_vertex(v.vid, v.quad_pts[:4], max_deriv=0)
            s = N[:, [keep[int(i)] for i in ids]].sum(axis=1)
            tts_min_pou_b = min(tts_min_pou_b, float(np.min(s)))

    # Also evaluate solid TTS spurious split counterexample (p=1, L=2, Remark 3.5)
    dom_sol = Domain2D.from_boxes(bbox=(-1.0, 3.0, 0.0, 2.0), boxes=[(-1.0, 3.0, 0.0, 2.0)])
    pos_sol = build_graph_poset_2d(dom_sol, 4, 2, max_level=2, quad_order=4)
    _, sol_diag = build_tts_space_2d(
        pos_sol, p=1,
        bg_cell_sets=[
            [(i, j) for j in range(2) for i in range(4)],
            [(i, j) for j in range(4) for i in range(8) if 0.5 <= -1.0 + (i + 0.5) * 0.5 <= 1.5],
            [(i, j) for j in range(8) for i in range(16) if 0.5 <= -1.0 + (i + 0.5) * 0.25 <= 1.5],
        ],
    )

    return {
        "rows": results_list,
        "tts_l3": tts_diag,
        "tts_l3_cross_branch_min_pou": float(tts_l3_min_pou_b),
        "tts_p1_cross_branch_min_pou": float(tts_min_pou_b),
        "tts_solid_spurious_splits": int(sol_diag["spurious_splits"]),
    }


def run_e3() -> Dict:
    """E3: Gap-uniform optimal convergence (p=1,2,3; delta_gap in {1e-2*h, 1e-6*h, 0})."""
    bbox = (0.0, 1.0, 0.0, 1.0)
    y_cut = 0.53  # off-grid line across all meshes
    grids = [4, 8, 16]
    gap_modes = [("1e-2h", 1e-2), ("1e-6h", 1e-6), ("0 (slit)", 0.0)]
    series = []

    for p in (1, 2, 3):
        for g_label, g_fac in gap_modes:
            pts_list = []
            for n in grids:
                h = 1.0 / n
                gap = g_fac * h
                yA = y_cut - 0.5 * gap
                yB = y_cut + 0.5 * gap
                if gap > 0:
                    dom = Domain2D.from_boxes(bbox=bbox, boxes=[(0.0, 1.0, 0.0, yA), (0.0, 1.0, yB, 1.0)])
                else:
                    dom = Domain2D.from_boxes(bbox=bbox, boxes=[(0.0, 1.0, 0.0, 1.0)], slits=[((0.0, y_cut), (1.0, y_cut))])

                pos = build_graph_poset_2d(dom, n, n, max_level=0, quad_order=p + 4)
                sp = build_dthb_2d(pos, p, [range(len(pos.levels[0].vertices))])

                # Zero normal flux on y=yA and y=yB so gap/slit faces are exact homogeneous Neumann!
                def uA(pts, ya=yA):
                    x, y = pts[:, 0], pts[:, 1]
                    return np.sin(math.pi * x) * np.cos(math.pi * (y - ya))

                def gA(pts, ya=yA):
                    x, y = pts[:, 0], pts[:, 1]
                    return np.column_stack([
                        math.pi * np.cos(math.pi * x) * np.cos(math.pi * (y - ya)),
                        -math.pi * np.sin(math.pi * x) * np.sin(math.pi * (y - ya)),
                    ])

                def fA(pts, ya=yA):
                    return 2.0 * (math.pi ** 2) * uA(pts, ya)

                def uB(pts, yb=yB):
                    x, y = pts[:, 0], pts[:, 1]
                    return (0.4 + x ** 2) * np.cos(2.0 * math.pi * (y - yb))

                def gB(pts, yb=yB):
                    x, y = pts[:, 0], pts[:, 1]
                    return np.column_stack([
                        2.0 * x * np.cos(2.0 * math.pi * (y - yb)),
                        -2.0 * math.pi * (0.4 + x ** 2) * np.sin(2.0 * math.pi * (y - yb)),
                    ])

                def fB(pts, yb=yB):
                    x, y = pts[:, 0], pts[:, 1]
                    return -2.0 * np.cos(2.0 * math.pi * (y - yb)) + 4.0 * (math.pi ** 2) * uB(pts, yb)

                def u_v(vid, pts):
                    ym = float(np.mean(pos.levels[0].vertices[vid].quad_pts[:, 1]))
                    return (uA(pts) if ym < y_cut else uB(pts)).reshape(-1, 1)

                segs = _outer_boundary_segs_2d(pos.levels[0], bbox, u_v)
                A, rhs = assemble_poisson_2d(
                    sp,
                    rhs_fn=lambda pts: np.where(pts[:, 1] < y_cut, fA(pts), fB(pts)),
                    dirichlet_segs=segs,
                    gamma_n=30.0,
                )
                G = assemble_ghost_penalty_2d(sp, gamma_g=1e-3, n_comp=1)
                u, _ = solve_linear_system(A + G, rhs)
                l2, h1 = eval_field_errors_2d(
                    sp, u,
                    exact_u=lambda pts: np.where(pts[:, 1] < y_cut, uA(pts), uB(pts)),
                    exact_grad=lambda pts: np.where(pts[:, 1:2] < y_cut, gA(pts), gB(pts)),
                    n_comp=1,
                )
                pts_list.append({"n": n, "h": h, "n_dof": int(sp.n_dof), "l2": float(l2), "h1": float(h1)})

            l2_rate = math.log(pts_list[-2]["l2"] / pts_list[-1]["l2"]) / math.log(2.0)
            h1_rate = math.log(pts_list[-2]["h1"] / pts_list[-1]["h1"]) / math.log(2.0)
            series.append({"p": p, "gap": g_label, "points": pts_list, "l2_rate": float(l2_rate), "h1_rate": float(h1_rate)})
    return {"series": series}


def run_e4() -> Dict:
    """E4: Slit-tip adaptive D-THB convergence (u = r^{1/2} sin(theta/2))."""
    bbox = (-1.0, 1.0, -1.0, 1.0)
    dom = Domain2D.from_boxes(bbox=bbox, boxes=[bbox], slits=[((-1.0, 0.0), (0.0, 0.0))])
    p = 2

    def u_crack(pts):
        x, y = pts[:, 0], pts[:, 1]
        r = np.hypot(x, y)
        theta = np.arctan2(y, x)
        return np.sqrt(r) * np.sin(0.5 * theta)

    def grad_crack(pts):
        x, y = pts[:, 0], pts[:, 1]
        r = np.maximum(1e-14, np.hypot(x, y))
        theta = np.arctan2(y, x)
        ur = 0.5 / np.sqrt(r) * np.sin(0.5 * theta)
        ut = 0.5 / np.sqrt(r) * np.cos(0.5 * theta)
        return np.column_stack([ur * np.cos(theta) - ut * np.sin(theta), ur * np.sin(theta) + ut * np.cos(theta)])

    uniform_pts = []
    for n in (4, 8, 16, 24):
        pos = build_graph_poset_2d(dom, n, n, max_level=0, quad_order=8)
        sp = build_dthb_2d(pos, p, [range(len(pos.levels[0].vertices))])
        segs = _outer_boundary_segs_2d(pos.levels[0], bbox, lambda vid, pts: u_crack(pts).reshape(-1, 1))
        A, rhs = assemble_poisson_2d(sp, lambda pts: np.zeros(len(pts)), segs, gamma_n=25.0)
        u, _ = solve_linear_system(A, rhs)
        l2, h1 = eval_field_errors_2d(sp, u, u_crack, grad_crack, n_comp=1)
        uniform_pts.append({"n": n, "n_dof": int(sp.n_dof), "l2": float(l2), "h1": float(h1)})

    adaptive_pts = []
    pos_max = build_graph_poset_2d(dom, 4, 4, max_level=4, quad_order=8)
    for L in range(0, 5):
        pos_L = GraphPoset2D(levels=pos_max.levels[: L + 1], pi=pos_max.pi[:L], children_of=pos_max.children_of[:L])
        U_sets = [list(range(len(pos_L.levels[0].vertices)))]
        for l in range(1, L + 1):
            prev = set(U_sets[-1])
            rad = 1.6 * (0.5 ** l)
            ul = [
                v.vid for v in pos_L.levels[l].vertices
                if pos_L.pi[l - 1][v.vid] in prev and math.hypot(float(np.mean(v.quad_pts[:, 0])), float(np.mean(v.quad_pts[:, 1]))) < rad
            ]
            U_sets.append(ul)
        sp = build_dthb_2d(pos_L, p, U_sets)
        segs = _outer_boundary_segs_2d(pos_L.levels[-1], bbox, lambda vid, pts: u_crack(pts).reshape(-1, 1))
        A, rhs = assemble_poisson_2d(sp, lambda pts: np.zeros(len(pts)), segs, gamma_n=25.0)
        u, _ = solve_linear_system(A, rhs)
        l2, h1 = eval_field_errors_2d(sp, u, u_crack, grad_crack, n_comp=1)
        adaptive_pts.append({"L": L, "n_dof": int(sp.n_dof), "l2": float(l2), "h1": float(h1)})
        if L == 4:
            _VIZ_DATA["e4"] = {
                "poset": pos_L,
                "space": sp,
                "u": u,
                "U_sets": U_sets,
            }

    u_slope = math.log(uniform_pts[-2]["h1"] / uniform_pts[-1]["h1"]) / math.log(uniform_pts[-1]["n_dof"] / uniform_pts[-2]["n_dof"])
    a_slope = math.log(adaptive_pts[-2]["h1"] / adaptive_pts[-1]["h1"]) / math.log(adaptive_pts[-1]["n_dof"] / adaptive_pts[-2]["n_dof"])
    return {"uniform": uniform_pts, "adaptive": adaptive_pts, "uniform_dof_rate": float(u_slope), "adaptive_dof_rate": float(a_slope)}


def run_e5() -> Dict:
    """E5a: small-cut sweep; E5b: thin-wall cantilever (zero uncut cells for t < h)."""
    # E5a
    p = 2
    n = 5
    h = 1.0 / n
    eps_list = [0.5, 1e-1, 1e-2, 1e-4, 1e-6]
    e5a_rows = []

    def u_mms(pts):
        return (np.sin(math.pi * pts[:, 0]) * np.sin(math.pi * pts[:, 1])).reshape(-1, 1)

    def g_mms(pts):
        x, y = pts[:, 0], pts[:, 1]
        return np.column_stack([
            math.pi * np.cos(math.pi * x) * np.sin(math.pi * y),
            math.pi * np.sin(math.pi * x) * np.cos(math.pi * y),
        ])

    def f_mms(pts):
        return 2.0 * (math.pi ** 2) * u_mms(pts).reshape(-1)

    for eps in eps_list:
        x_end = 1.0 - (1.0 - eps) * h  # cuts rightmost column at fraction eps
        dom = Domain2D.from_boxes(bbox=(0.0, 1.0, 0.0, 1.0), boxes=[(0.0, x_end, 0.0, 1.0)])
        pos = build_graph_poset_2d(dom, n, n, max_level=0, quad_order=6)
        sp = build_dthb_2d(pos, p, [range(len(pos.levels[0].vertices))])

        # Dirichlet on x=0, y=0, y=1, and cut face x=x_end
        segs = []
        for v in pos.levels[0].vertices:
            for poly in v.polys:
                for k in range(len(poly)):
                    p0, p1 = poly[k], poly[(k + 1) % len(poly)]
                    normal = None
                    if abs(p0[0]) < 1e-11 and abs(p1[0]) < 1e-11:
                        normal = (-1.0, 0.0)
                    elif abs(p0[0] - x_end) < 1e-11 and abs(p1[0] - x_end) < 1e-11:
                        normal = (1.0, 0.0)
                    elif abs(p0[1]) < 1e-11 and abs(p1[1]) < 1e-11:
                        normal = (0.0, -1.0)
                    elif abs(p0[1] - 1.0) < 1e-11 and abs(p1[1] - 1.0) < 1e-11:
                        normal = (0.0, 1.0)
                    if normal is not None and math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 1e-13:
                        segs.append(BoundarySegment2D(v.vid, p0, p1, normal, u_mms))

        A, rhs = assemble_poisson_2d(sp, f_mms, segs, gamma_n=25.0)
        u_un, cond_un = solve_linear_system(A, rhs)
        _, h1_un = eval_field_errors_2d(sp, u_un, lambda pts: u_mms(pts).reshape(-1), g_mms, n_comp=1)

        G = assemble_ghost_penalty_2d(sp, gamma_g=0.05, n_comp=1)
        u_gh, cond_gh = solve_linear_system(A + G, rhs)
        _, h1_gh = eval_field_errors_2d(sp, u_gh, lambda pts: u_mms(pts).reshape(-1), g_mms, n_comp=1)

        C_ag, ag_info = build_agfem_extension_2d(sp, eta0=0.25, k_max=6)
        A_ag = (C_ag.T @ A @ C_ag).tocsr()
        u_ag_red, cond_ag = solve_linear_system(A_ag, C_ag.T @ rhs)
        u_ag = C_ag @ u_ag_red
        _, h1_ag = eval_field_errors_2d(sp, u_ag, lambda pts: u_mms(pts).reshape(-1), g_mms, n_comp=1)

        e5a_rows.append({
            "eps": eps,
            "cond_unstab": float(cond_un),
            "h1_unstab": float(h1_un),
            "cond_ghost": float(cond_gh),
            "h1_ghost": float(h1_gh),
            "cond_agfem": float(cond_ag),
            "h1_agfem": float(h1_ag),
            "agfem_roots": int(ag_info["n_roots"]),
        })

    # E5b: Thin-wall cantilever with 0 uncut cells when t/h < 1
    # Background box [0, 1] x [0, 0.5] with nx=12, ny=4 -> h_y = 0.125, h_x = 1/12
    # Center wall vertically around y = 0.25 (straddling y=0.25 grid line!) so at t < 2*h_y, wait:
    # Put wall strictly inside cell row j=1 ([0.125, 0.25]) when t/h <= 1, or straddling y=0.1875!
    # At y_center = 0.1875 (center of row j=1 [0.125, 0.25]), for t/h < 1 (t < 0.125), ZERO uncut cells exist!
    # For t/h = 2.0 (t = 0.25), wall [0.0625, 0.3125] crosses j=0,1,2 -> wait: j=1 [0.125, 0.25] IS uncut!
    # For t/h = 1.0 (t = 0.125), wall [0.125, 0.25] fills j=1 -> uncut! Wait: shift center by +0.02 -> ZERO uncut cells for t/h <= 1.0!
    bbox_tw = (0.0, 1.0, 0.0, 0.5)
    nx_tw, ny_tw = 12, 4
    hy_tw = 0.125
    y_c = 0.20  # off-center inside [0.125, 0.25], so for t/h <= 1.0 ZERO cells are completely uncut!
    E_mod, nu_mod = 1000.0, 0.3
    e5b_rows = []

    for ratio in (2.0, 1.0, 0.5, 0.25):
        t = ratio * hy_tw
        y_lo, y_hi = y_c - 0.5 * t, y_c + 0.5 * t
        # End-loaded Timoshenko cantilever reference (plane strain):
        # E' = E / (1 - nu^2), I = t^3 / 12, P_load = t^3 (so tip deflection stays O(1))
        P_tot = 10.0 * (t ** 3)
        q_trac = P_tot / t  # downward traction at x = 1
        E_eff = E_mod / (1.0 - nu_mod ** 2)
        I_beam = (t ** 3) / 12.0
        L_beam = 1.0
        nu_eff = nu_mod / (1.0 - nu_mod)
        # Converged 2D reference on aligned mesh matching [0, 1] x [y_lo, y_hi]
        dom_ref = Domain2D.from_boxes(bbox=(0.0, 1.0, y_lo, y_hi), boxes=[(0.0, 1.0, y_lo, y_hi)])
        pos_ref = build_graph_poset_2d(dom_ref, 32, 8, max_level=0, quad_order=6)
        sp_ref = build_dthb_2d(pos_ref, 2, [range(len(pos_ref.levels[0].vertices))])
        segs_clamp_ref = _clamp_segs_2d(pos_ref.levels[0], x_clamp=0.0)
        segs_load_ref = [
            BoundarySegment2D(v.vid, p0, p1, (1.0, 0.0), lambda pts, qt=q_trac: np.tile([0.0, -qt], (len(pts), 1)))
            for v in pos_ref.levels[0].vertices for poly in v.polys for k in range(len(poly))
            for p0, p1 in [(poly[k], poly[(k + 1) % len(poly)])]
            if abs(p0[0] - 1.0) < 1e-11 and abs(p1[0] - 1.0) < 1e-11
        ]
        A_r, rhs_r = assemble_elasticity_2d(sp_ref, lambda pts: np.zeros((len(pts), 2)), segs_clamp_ref, E=E_mod, nu=nu_mod, gamma_n=30.0, neumann_segs=segs_load_ref)
        u_r, _ = solve_linear_system(A_r, rhs_r)
        # Tip deflection at (1.0, y_c)
        vid_tip_r = [v.vid for v in pos_ref.levels[0].vertices if v.box[0] <= 0.99 <= v.box[1] and v.box[2] <= y_c <= v.box[3]][0]
        ids_r, [N_r] = sp_ref.eval_on_vertex(vid_tip_r, np.array([[1.0, y_c]]), max_deriv=0)
        w_ref = float((N_r @ u_r[2 * ids_r + 1])[0])

        # Immersed mesh
        dom_tw = Domain2D.from_boxes(bbox=bbox_tw, boxes=[(0.0, 1.0, y_lo, y_hi)])
        pos_tw = build_graph_poset_2d(dom_tw, nx_tw, ny_tw, max_level=0, quad_order=6)
        sp_tw = build_dthb_2d(pos_tw, 2, [range(len(pos_tw.levels[0].vertices))])
        n_uncut = sum(1 for v in pos_tw.levels[0].vertices if v.is_uncut)
        segs_c = _clamp_segs_2d(pos_tw.levels[0], x_clamp=0.0)
        segs_l = [
            BoundarySegment2D(v.vid, p0, p1, (1.0, 0.0), lambda pts, qt=q_trac: np.tile([0.0, -qt], (len(pts), 1)))
            for v in pos_tw.levels[0].vertices for poly in v.polys for k in range(len(poly))
            for p0, p1 in [(poly[k], poly[(k + 1) % len(poly)])]
            if abs(p0[0] - 1.0) < 1e-11 and abs(p1[0] - 1.0) < 1e-11
        ]
        A_tw, rhs_tw = assemble_elasticity_2d(sp_tw, lambda pts: np.zeros((len(pts), 2)), segs_c, E=E_mod, nu=nu_mod, gamma_n=30.0, neumann_segs=segs_l)

        vid_tip = [v.vid for v in pos_tw.levels[0].vertices if v.box[0] <= 0.999 <= v.box[1] and any(y_lo <= p[1] <= y_hi for p in v.quad_pts) and v.box[2] <= y_c <= v.box[3]][0]

        def tip_err(u_sol: np.ndarray) -> float:
            ids_t, [N_t] = sp_tw.eval_on_vertex(vid_tip, np.array([[1.0, y_c]]), max_deriv=0)
            w_h = float((N_t @ u_sol[2 * ids_t + 1])[0])
            return abs(w_h - w_ref) / abs(w_ref)

        # 1. G_l-AgFEM with standard interior threshold eta0 = 0.65 (fails when zero uncut/fat roots)
        C_ag, ag_info = build_agfem_extension_2d(sp_tw, eta0=0.65, k_max=6)
        if C_ag is not None:
            Cv = apply_vector_extension(C_ag, 2)
            u_ag_r, cond_ag = solve_linear_system((Cv.T @ A_tw @ Cv).tocsr(), Cv.T @ rhs_tw)
            err_ag = tip_err(Cv @ u_ag_r)
        else:
            cond_ag, err_ag = None, None

        # 2. E_l-Ghost Penalty (gamma_g = 0.05)
        G_tw = assemble_ghost_penalty_2d(sp_tw, gamma_g=0.05, n_comp=2, E_scale=E_mod)
        u_gh, cond_gh = solve_linear_system(A_tw + G_tw, rhs_tw)
        err_gh = tip_err(u_gh)

        # 3. Chu-Martin-Reif extension (eta_thresh = min(0.12, 0.35 * ratio))
        C_cmr, cmr_info = build_cmr_extension_2d(sp_tw, eta_thresh=min(0.15, 0.35 * ratio))
        Cv_cmr = apply_vector_extension(C_cmr, 2)
        u_cmr_r, cond_cmr = solve_linear_system((Cv_cmr.T @ A_tw @ Cv_cmr).tocsr(), Cv_cmr.T @ rhs_tw)
        err_cmr = tip_err(Cv_cmr @ u_cmr_r)

        e5b_rows.append({
            "t_over_h": ratio,
            "n_uncut": int(n_uncut),
            "w_ref": float(w_ref),
            "agfem_root_ok": bool(ag_info["root_reachable"]),
            "agfem_err": float(err_ag) if err_ag is not None else None,
            "agfem_cond": float(cond_ag) if cond_ag is not None else None,
            "ghost_err": float(err_gh),
            "ghost_cond": float(cond_gh),
            "cmr_err": float(err_cmr),
            "cmr_cond": float(cond_cmr),
        })

    return {"e5a": e5a_rows, "e5b": e5b_rows}


def run_e6() -> Dict:
    """E6: Coarse discrete cohomology preview (closed ring, C-ring slit, sub-cell hole)."""
    def in_ring(x: float, y: float) -> bool:
        return (0.0 < x < 4.0 and 0.0 < y < 4.0) and not (1.2 <= x <= 2.8 and 1.2 <= y <= 2.8)

    dom_ring = Domain2D(bbox=(0.0, 4.0, 0.0, 4.0), solids=[], custom_contains=in_ring)
    g_ring = build_graph_poset_2d(dom_ring, 5, 5, max_level=0, quad_order=4).levels[0]

    h_c = 4.0 / 5.0
    half_gap_c = 0.5 * 1e-4 * h_c
    dom_c = Domain2D.from_boxes(
        bbox=(0.0, 4.0, 0.0, 4.0),
        boxes=[(0.0, 4.0, 0.0, 1.2), (0.0, 4.0, 2.8, 4.0), (0.0, 1.2, 1.2, 2.8),
               (2.8, 4.0, 1.2, 2.0 - half_gap_c), (2.8, 4.0, 2.0 + half_gap_c, 2.8)],
    )
    g_c = build_graph_poset_2d(dom_c, 5, 5, max_level=0, quad_order=4).levels[0]

    dom_sub = Domain2D(
        bbox=(-1.0, 1.0, -1.0, 1.0),
        solids=[],
        custom_contains=lambda x, y: (-1.0 < x < 1.0 and -1.0 < y < 1.0) and (x * x + y * y > 0.05 ** 2),
    )
    g_sub = build_graph_poset_2d(dom_sub, 2, 2, max_level=0, quad_order=4).levels[0]

    rows = []
    viz_cases = []
    for name, dom_title, gl, exact, tag in [
        ("Closed ring (5x5)", "Closed ring ($5{\\times}5$)", g_ring, (1, 1), None),
        ("C-ring slit 1e-4h (5x5)", "C-ring slit ($10^{-4}h$, $5{\\times}5$)", g_c, (1, 0), "slit"),
        ("Sub-cell hole r=0.05 (2x2)", "Sub-cell hole ($r=0.05$, $2{\\times}2$)", g_sub, (1, 1), "hole"),
    ]:
        r_std = build_diversified_derham_2d(gl, p=1, diversified=False).verify_complex_and_betti()
        r_div = build_diversified_derham_2d(gl, p=1, diversified=True).verify_complex_and_betti()
        rows.append({
            "domain": name,
            "exact_b0": exact[0],
            "exact_b1": exact[1],
            "std_b0": r_std["b0"],
            "std_b1": r_std["b1"],
            "div_b0": r_div["b0"],
            "div_b1": r_div["b1"],
            "complex_res": r_div["complex_residual"],
        })
        viz_cases.append((dom_title, gl, exact, (r_std["b0"], r_std["b1"]), (r_div["b0"], r_div["b1"]), tag))
    _VIZ_DATA["e6"] = {"cases": viz_cases}
    return {"rows": rows}


def run_e7() -> Dict:
    """E7: 3D two-plate p=2 off-dyadic branch-independent D-THB elasticity (delta_gap = 1e-6*h and 0)."""
    p = 2
    bbox = (0.0, 2.0, 0.0, 0.5, 0.0, 0.5)  # nx0=4, ny0=1, nz0=1 -> hx=hy=hz=0.5
    nx0, ny0, nz0 = 4, 1, 1
    # Off-dyadic z_mid=0.23 does not align with L=0 (z=0,0.5) or L=1 (z=0.25) faces
    z_mid = 0.23
    out_rows = []

    for g_label, gap in [("1e-6h", 1e-6 * 0.5), ("0 (slit)", 0.0)]:
        if gap > 0:
            slabs = [(0.0, 2.0, 0.0, 0.5, 0.0, z_mid - 0.5 * gap), (0.0, 2.0, 0.0, 0.5, z_mid + 0.5 * gap, 0.5)]
        else:
            slabs = [(0.0, 2.0, 0.0, 0.5, 0.0, z_mid), (0.0, 2.0, 0.0, 0.5, z_mid, 0.5)]
        poset = build_box_poset_3d(bbox, slabs, nx0, ny0, nz0, max_level=1, quad_1d_n=4)

        # Branch-independent U1: refine ONLY lower plate (z < z_mid) on x >= 1.0
        U0 = list(range(len(poset.levels[0].vertices)))
        U1_branch = [
            v.vid for v in poset.levels[1].vertices
            if v.sub_box[5] <= z_mid + 1e-12 and v.sub_box[0] >= 1.0 - 1e-12
        ]
        # Full-cell comparison: refine same (x, y) columns across BOTH lower and upper plates
        cells_1 = {poset.levels[1].vertices[vid].cell_ijk[:2] for vid in U1_branch}
        U1_full = [v.vid for v in poset.levels[1].vertices if v.cell_ijk[:2] in cells_1]

        sp_br = build_dthb_3d(poset, p=p, U_sets=[U0, U1_branch])
        sp_fu = build_dthb_3d(poset, p=p, U_sets=[U0, U1_full])

        # Verify PoU on branch-refined space
        pou_err = 0.0
        for v in poset.levels[1].vertices:
            _, [N] = sp_br.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
            pou_err = max(pou_err, float(np.max(np.abs(N.sum(axis=1) - 1.0))))

        clamp_faces = [
            (v.vid, 0.0, lambda pts: np.zeros((len(pts), 3)))
            for v in poset.levels[1].vertices if abs(v.sub_box[0]) < 1e-12
        ]
        A3, rhs3 = assemble_elasticity_3d(
            sp_br,
            body_fn=lambda pts: np.where(pts[:, 2:3] < z_mid, np.array([[0.0, 0.0, -1.0]]), np.array([[0.0, 0.0, 0.0]])),
            clamp_faces=clamp_faces,
            E=100.0,
            nu=0.3,
            gamma_n=25.0,
        )
        u3 = spsolve(A3, rhs3)
        na = nb = 0.0
        for v in poset.levels[1].vertices:
            ids, [N] = sp_br.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
            val = float(np.sum(v.quad_wts * ((N @ u3[3 * ids]) ** 2 + (N @ u3[3 * ids + 1]) ** 2 + (N @ u3[3 * ids + 2]) ** 2)))
            if v.sub_box[5] <= z_mid + 1e-12:
                na += val
            else:
                nb += val
        leak = math.sqrt(nb) / max(1e-30, math.sqrt(na))
        out_rows.append({
            "gap": g_label,
            "p": p,
            "z_mid": z_mid,
            "dof_branch": int(3 * sp_br.n_dof),
            "dof_full": int(3 * sp_fu.n_dof),
            "savings_pct": 100.0 * (1.0 - sp_br.n_dof / sp_fu.n_dof),
            "pou_err": float(pou_err),
            "leakage": float(leak),
        })
        if g_label == "1e-6h":
            _VIZ_DATA["e7"] = {
                "poset": poset,
                "space": sp_br,
                "u": u3,
                "U1_branch": U1_branch,
                "z_mid": z_mid,
                "bbox": bbox,
                "gap": gap,
            }
    return {"rows": out_rows}


def _fmt_sci_math(x: float) -> str:
    """Format float as bare LaTeX math (no surrounding $), e.g., 9.96 \\times 10^{-1} or 0."""
    if x == 0.0 or abs(x) < 1e-30:
        return "0"
    exp = int(math.floor(math.log10(abs(x))))
    coeff = x / (10.0 ** exp)
    if abs(round(coeff, 2)) >= 10.0:
        coeff /= 10.0
        exp += 1
    return f"{coeff:.2f} \\times 10^{{{exp}}}"


def _fmt_sci_cell(x: float) -> str:
    return f"${_fmt_sci_math(x)}$"


def _fmt_pow10_cell(x: float, zero_label: str = "$0$") -> str:
    """Format exact negative powers of 10 cleanly as $10^{k}$ and ordinary decimals in math mode."""
    if x == 0.0 or abs(x) < 1e-30:
        return zero_label
    logv = math.log10(abs(x))
    exp = int(round(logv))
    if abs(logv - exp) < 1e-9 and exp <= -1 and abs(x - 10.0 ** exp) < 1e-12:
        if exp == -1 and abs(x - 0.1) < 1e-12:
            return "$10^{-1}$"
        return f"$10^{{{exp}}}$"
    return f"${x:.2f}$"


def _fmt_macro(val_expr: str) -> str:
    return f"\\ensuremath{{{val_expr}}}"


def write_outputs(all_res: Dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    for k, v in all_res.items():
        (RESULTS_DIR / f"{k}.json").write_text(json.dumps(v, indent=2))

    # Macros (proper \times 10^{exp} inside \ensuremath so math rendering never prints 9.96e-01)
    e1 = all_res["e1"]["rows"]
    e1_last = e1[-1]  # delta = 0 slit
    e2_rows = all_res["e2"]["rows"]
    e3_p3 = [s for s in all_res["e3"]["series"] if s["p"] == 3][0]
    e5a_last = all_res["e5"]["e5a"][-1]
    e5b_half = [r for r in all_res["e5"]["e5b"] if abs(r["t_over_h"] - 0.5) < 1e-9][0]
    e6_c = [r for r in all_res["e6"]["rows"] if "C-ring" in r["domain"]][0]
    e7_rows = all_res["e7"]["rows"]

    macros = [
        "% Auto-generated from sim/experiments.py",
        f"\\newcommand{{\\valEOneLeakStd}}{{{_fmt_macro(_fmt_sci_math(e1_last['leak_std']))}}}",
        f"\\newcommand{{\\valEOneLeakVox}}{{{_fmt_macro(_fmt_sci_math(e1_last['leak_vox']))}}}",
        f"\\newcommand{{\\valEOneLeakDthb}}{{{_fmt_macro(_fmt_sci_math(e1_last['leak_exact']))}}}",
        f"\\newcommand{{\\valETwoDofDthb}}{{{e2_rows[0]['n_dof']}}}",
        f"\\newcommand{{\\valETwoDofFull}}{{{e2_rows[1]['n_dof']}}}",
        f"\\newcommand{{\\valETwoPouDthb}}{{{_fmt_macro(_fmt_sci_math(e2_rows[0]['pou_err']))}}}",
        f"\\newcommand{{\\valETwoPouTts}}{{{all_res['e2']['tts_l3_cross_branch_min_pou']:.3f}}}",
        f"\\newcommand{{\\valEThreeRatePThree}}{{{e3_p3['l2_rate']:.2f}}}",
        f"\\newcommand{{\\valEFiveAGhostCond}}{{{_fmt_macro(_fmt_sci_math(e5a_last['cond_ghost']))}}}",
        f"\\newcommand{{\\valEFiveAAgfemCond}}{{{_fmt_macro(_fmt_sci_math(e5a_last['cond_agfem']))}}}",
        f"\\newcommand{{\\valEFiveBThinGhostErr}}{{{100.0 * e5b_half['ghost_err']:.2f}\\%}}",
        f"\\newcommand{{\\valEFiveBThinCmrErr}}{{{100.0 * e5b_half['cmr_err']:.2f}\\%}}",
        f"\\newcommand{{\\valESixSlitBettiStd}}{{{e6_c['std_b1']}}}",
        f"\\newcommand{{\\valESixSlitBettiDiv}}{{{e6_c['div_b1']}}}",
        f"\\newcommand{{\\valESevenLeakDthb}}{{{_fmt_macro(_fmt_sci_math(e7_rows[0]['leakage']))}}}",
        f"\\newcommand{{\\valESevenDofSavings}}{{{e7_rows[0]['savings_pct']:.0f}\\%}}",
    ]
    (GEN_DIR / "macros.tex").write_text("\n".join(macros) + "\n")

    # Table 1 (gap decoupling sweep)
    t1 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Cross-gap leakage $\\|\\bm{u}_B\\|_{L^2}/\\|\\bm{u}_A\\|_{L^2}$ in 2D plane-strain elasticity ($p=2$). The $8{\\times}8$ voxelization resolves $\\delta_{\\mathrm{gap}}=0.30h$ but bridges gaps of $0.10h$ and below.}",
        "\\label{tab:e1}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        "$\\delta_{\\mathrm{gap}}/h$ & Std.\\ Leak & Vox.\\ ($8{\\times}8$) Leak & Exact $G_\\ell$ Leak & Std.\\ DOFs & Exact $G_\\ell$ DOFs & $\\kappa(A_{\\mathrm{Exact}})$ \\\\",
        "\\midrule",
    ]
    for r in e1:
        g = "$0$ (slit)" if r["gap_over_h"] == 0.0 else _fmt_pow10_cell(r["gap_over_h"])
        t1.append(f"{g} & {_fmt_sci_cell(r['leak_std'])} & {_fmt_sci_cell(r['leak_vox'])} & {_fmt_sci_cell(r['leak_exact'])} & {r['dof_std']} & {r['dof_exact']} & {_fmt_sci_cell(r['cond_exact'])} \\\\")
    t1.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "tab_e1.tex").write_text("\n".join(t1) + "\n")

    # Table 2 (branch-independent adaptivity)
    t2 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{Branch-independent $L=3$ D-THB ($p=2$, $\\delta_{\\mathrm{gap}}=10^{-2}h_0$, $y_{\\mathrm{mid}}=0.47$) versus full-cell THB and Truncate-then-Split (TTS).}",
        "\\label{tab:e2}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        "Method & DOFs & PoU Error & $L^2$ Err (A) & $H^1$ Err (A) & $L^2$ Err (B) & $\\kappa(A)$ \\\\",
        "\\midrule",
    ]
    for r in e2_rows:
        t2.append(f"{r['method']} & {r['n_dof']} & {_fmt_sci_cell(r['pou_err'])} & {_fmt_sci_cell(r['l2_A'])} & {_fmt_sci_cell(r['h1_A'])} & {_fmt_sci_cell(r['l2_B'])} & {_fmt_sci_cell(r['cond'])} \\\\")
    t2.append(
        f"\\midrule\n\\multicolumn{{7}}{{@{{}}l@{{}}}}{{\\footnotesize TTS ($p=2, L=3$): cross-branch unrefined PoU min $= {all_res['e2']['tts_l3_cross_branch_min_pou']:.3f}$. "
        f"Remark~\\ref{{rem:tts_failure}} ($p=1$): solid splits $= {all_res['e2']['tts_solid_spurious_splits']}$, $L=1$ PoU min $= {all_res['e2']['tts_p1_cross_branch_min_pou']:.3f}$.}} \\\\"
    )
    t2.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "tab_e2.tex").write_text("\n".join(t2) + "\n")

    # Table 3 (gap-uniform convergence)
    t3 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Gap-uniform convergence rates ($h\\in\\{1/4,1/8,1/16\\}$, asymptotic slope on $1/8\\to 1/16$, full-face $q=1,\\dots,p$ ghost penalty).}",
        "\\label{tab:e3}",
        "\\begin{tabular}{@{}llcccc@{}}",
        "\\toprule",
        "$p$ & $\\delta_{\\mathrm{gap}}$ & Finest $L^2$ Error & Finest $H^1$ Error & $L^2$ Rate & $H^1$ Rate \\\\",
        "\\midrule",
    ]
    def _fmt_gap_label(lbl: str, h_sym: str = "h") -> str:
        if lbl == "1e-2h":
            return f"$10^{{-2}}{h_sym}$"
        if lbl == "1e-6h":
            return f"$10^{{-6}}{h_sym}$"
        if lbl == "1e-4h":
            return f"$10^{{-4}}{h_sym}$"
        if lbl == "0 (slit)":
            return "$0$ (slit)"
        return lbl

    for s in all_res["e3"]["series"]:
        last = s["points"][-1]
        t3.append(f"{s['p']} & {_fmt_gap_label(s['gap'], 'h')} & {_fmt_sci_cell(last['l2'])} & {_fmt_sci_cell(last['h1'])} & {s['l2_rate']:.2f} & {s['h1_rate']:.2f} \\\\")
    t3.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "tab_e3.tex").write_text("\n".join(t3) + "\n")

    # Table 4 (slit-tip singularity)
    e4 = all_res["e4"]
    t4 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Slit-tip singularity $u(r,\\theta)=r^{1/2}\\sin(\\theta/2)$ ($p=2$): uniform refinement versus tip-graded adaptive D-THB.}",
        "\\label{tab:e4}",
        "\\begin{tabular}{@{}lccc|lccc@{}}",
        "\\toprule",
        "Uniform Mesh & $N_{\\mathrm{DOF}}$ & $L^2$ Error & $H^1$ Error & D-THB Level & $N_{\\mathrm{DOF}}$ & $L^2$ Error & $H^1$ Error \\\\",
        "\\midrule",
    ]
    max_r = max(len(e4["uniform"]), len(e4["adaptive"]))
    for i in range(max_r):
        if i < len(e4["uniform"]):
            u_r = e4["uniform"][i]
            lhs = f"${u_r['n']}\\times {u_r['n']}$ & {u_r['n_dof']} & {_fmt_sci_cell(u_r['l2'])} & {_fmt_sci_cell(u_r['h1'])}"
        else:
            lhs = "-- & -- & -- & --"
        if i < len(e4["adaptive"]):
            a_r = e4["adaptive"][i]
            rhs = f"$L={a_r['L']}$ & {a_r['n_dof']} & {_fmt_sci_cell(a_r['l2'])} & {_fmt_sci_cell(a_r['h1'])}"
        else:
            rhs = "-- & -- & -- & --"
        t4.append(f"{lhs} & {rhs} \\\\")
    t4.append(f"\\midrule\n\\multicolumn{{8}}{{@{{}}l@{{\\quad}}}}{{\\footnotesize Final-step algebraic $H^1$ DOF rate: Uniform $= {e4['uniform_dof_rate']:.2f}$, Pre-asymptotic D-THB $= {e4['adaptive_dof_rate']:.2f}$ (asymptotic 2D $p=2$ ceiling $= 1.00$).}} \\\\")
    t4.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "tab_e4.tex").write_text("\n".join(t4) + "\n")

    # Table 5 (small-cut conditioning & thin-wall cantilever)
    t5 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Small-cut conditioning sweep (top, $\\eta_0=0.25$) and thin-wall cantilever dichotomy (bottom, $\\eta_0=0.65$; $0$ uncut cells for $t/h \\le 1$, $V_L^{\\mathrm{root}}=\\emptyset$ for $t/h \\le 0.50$).}",
        "\\label{tab:e5}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        "Cut $\\epsilon$ & $\\kappa_{\\mathrm{Unstab}}$ & $\\kappa_{E_\\ell\\text{-Ghost}}$ & $\\kappa_{G_\\ell\\text{-AgFEM}}$ & $H^1_{\\mathrm{Ghost}}$ & $H^1_{\\mathrm{AgFEM}}$ & Roots \\\\",
        "\\midrule",
    ]
    for r in all_res["e5"]["e5a"]:
        t5.append(f"{_fmt_pow10_cell(r['eps'])} & {_fmt_sci_cell(r['cond_unstab'])} & {_fmt_sci_cell(r['cond_ghost'])} & {_fmt_sci_cell(r['cond_agfem'])} & {_fmt_sci_cell(r['h1_ghost'])} & {_fmt_sci_cell(r['h1_agfem'])} & {r['agfem_roots']} \\\\")
    t5.extend([
        "\\midrule",
        "Wall $t/h$ & Uncut Cells & AgFEM Tip Err & Tip Err (Ghost) & Tip Err (CMR) & $\\kappa_{\\mathrm{Ghost}}$ & $\\kappa_{\\mathrm{CMR}}$ \\\\",
        "\\midrule",
    ])
    for r in all_res["e5"]["e5b"]:
        ag_s = f"{100*r['agfem_err']:.2f}\\%" if r["agfem_root_ok"] else "No root"
        t5.append(f"${r['t_over_h']:.2f}$ & {r['n_uncut']} & {ag_s} & {100*r['ghost_err']:.2f}\\% & {100*r['cmr_err']:.2f}\\% & {_fmt_sci_cell(r['ghost_cond'])} & {_fmt_sci_cell(r['cmr_cond'])} \\\\")
    t5.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "tab_e5.tex").write_text("\n".join(t5) + "\n")

    # Table 6 (discrete cohomology)
    t6 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Single-level discrete cohomology ($p=1$): Betti numbers of standard and diversified de Rham complexes against the exact values.}",
        "\\label{tab:e6}",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        "Domain & Exact $(b_0,b_1)$ & Standard $(b_0,b_1)$ & Diversified $(b_0,b_1)$ & $\\|\\mathsf{D}^1 \\mathsf{D}^0\\|_\\infty$ \\\\",
        "\\midrule",
    ]
    for r in all_res["e6"]["rows"]:
        dom_tex = (
            r["domain"]
            .replace("1e-4h", "$10^{-4}h$")
            .replace("5x5", "$5{\\times}5$")
            .replace("2x2", "$2{\\times}2$")
            .replace("r=0.05", "$r=0.05$")
        )
        t6.append(f"{dom_tex} & $({r['exact_b0']}, {r['exact_b1']})$ & $({r['std_b0']}, {r['std_b1']})$ & $({r['div_b0']}, {r['div_b1']})$ & {_fmt_sci_cell(r['complex_res'])} \\\\")
    t6.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "tab_e6.tex").write_text("\n".join(t6) + "\n")

    # Table 7 (3D elasticity)
    p_e7 = e7_rows[0]["p"]
    z_e7 = e7_rows[0]["z_mid"]
    t7 = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Three-dimensional two-plate branch-independent D-THB elasticity ($p={p_e7}$, $4\\times 1\\times 1$ base grid, off-dyadic cut $z_{{\\mathrm{{mid}}}}={z_e7:.2f}$; $L=1$ on Plate A, $L=0$ on Plate B).}}",
        "\\label{tab:e7}",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        "$\\delta_{\\mathrm{gap}}$ & D-THB DOFs & Full-Cell DOFs & Savings & PoU Error & Leakage \\\\",
        "\\midrule",
    ]
    for r in e7_rows:
        t7.append(f"{_fmt_gap_label(r['gap'], 'h_0')} & {r['dof_branch']} & {r['dof_full']} & {r['savings_pct']:.0f}\\% & {_fmt_sci_cell(r['pou_err'])} & {_fmt_sci_cell(r['leakage'])} \\\\")
    t7.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "tab_e7.tex").write_text("\n".join(t7) + "\n")

    _write_figures(all_res)


def _write_figures(all_res: Dict) -> None:
    import matplotlib.patches as mpatches
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9})

    # 1. Figure E1: Deformed Plates across delta_gap = 1e-6*h
    if "e1" in _VIZ_DATA:
        d1 = _VIZ_DATA["e1"]
        fig, axes = plt.subplots(1, 3, figsize=(11.0, 2.8), sharey=True)
        # Scale displacement visually so deflection is easy to see
        ex_u = np.nanmax(np.abs(d1["ex_A"][2]))
        amp = 0.08 / max(1e-12, float(ex_u))
        for ax, (title, key_a, key_b) in zip(
            axes,
            [
                ("Standard Immersed (couples B)", "std_A", "std_B"),
                ("Voxel $8{\\times}8$ (couples B)", "vox_A", "vox_B"),
                ("Exact $G_\\ell$ D-THB (decoupled)", "ex_A", "ex_B"),
            ],
        ):
            for (key, col, lbl) in [(key_a, OI_BLUE, "Plate A (loaded)"), (key_b, OI_ORANGE, "Plate B (unloaded)")]:
                X, Y, Z = d1[key]
                Xd = X + amp * Z[:, :, 0]
                Yd = Y + amp * Z[:, :, 1]
                # Draw undeformed bounding outline in dashed gray
                ax.plot([X[0, 0], X[0, -1], X[-1, -1], X[-1, 0], X[0, 0]], [Y[0, 0], Y[0, -1], Y[-1, -1], Y[-1, 0], Y[0, 0]], color="#888888", ls="--", lw=0.7)
                # Fill deformed polygon outline + horizontal fibers
                bx = np.concatenate([Xd[0, :], Xd[:, -1], Xd[-1, ::-1], Xd[::-1, 0]])
                by = np.concatenate([Yd[0, :], Yd[:, -1], Yd[-1, ::-1], Yd[::-1, 0]])
                ax.fill(bx, by, facecolor=col, alpha=0.30, edgecolor=col, lw=1.4, label=lbl)
            ax.set_title(title)
            ax.set_xlabel("$x$")
            ax.set_xlim(-0.04, 1.06)
            ax.set_ylim(-0.08, 0.48)
            ax.grid(True, alpha=0.25)
        axes[0].set_ylabel("$y$ (deflection $\\times$scaled)")
        axes[-1].legend(loc="lower left", fontsize=7.5, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(FIGS_DIR / "fig_e1_fields.pdf", bbox_inches="tight")
        plt.close(fig)

    # 2. Figure E2 + E4: Branch-Independent & Crack-Tip Adaptive Meshes + Contours
    if "e2" in _VIZ_DATA and "e4" in _VIZ_DATA:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8))
        d2 = _VIZ_DATA["e2"]
        pos2, sp2, u2, ym2 = d2["poset"], d2["space"], d2["u"], d2["y_mid"]
        # Shade evaluated quadrature field on Plate A & Plate B separately (no bleeding across slit!)
        pts_a_x, pts_a_y, vals_a = [], [], []
        pts_b_x, pts_b_y, vals_b = [], [], []
        gl_2 = pos2.levels[-1]
        for v in gl_2.vertices:
            ids, [N] = sp2.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
            uh = N @ u2[ids]
            ym = float(np.mean(v.quad_pts[:, 1]))
            if ym < ym2:
                pts_a_x.extend(v.quad_pts[:, 0]); pts_a_y.extend(v.quad_pts[:, 1]); vals_a.extend(uh)
            else:
                pts_b_x.extend(v.quad_pts[:, 0]); pts_b_y.extend(v.quad_pts[:, 1]); vals_b.extend(uh)
        all_v = vals_a + vals_b
        levels_2 = np.linspace(float(np.min(all_v)), float(np.max(all_v)), 17)
        sc = ax1.tricontourf(pts_a_x, pts_a_y, vals_a, levels=levels_2, cmap="viridis")
        ax1.tricontourf(pts_b_x, pts_b_y, vals_b, levels=levels_2, cmap="viridis")
        # Overlay active leaf vertex boxes: coarsest active level on each physical piece
        for l_idx, gl_l in enumerate(pos2.levels):
            ul_next = set(d2["U_sets"][l_idx + 1]) if l_idx + 1 < len(d2["U_sets"]) else set()
            ul_cur = set(d2["U_sets"][l_idx])
            for v in gl_l.vertices:
                if v.vid not in ul_cur:
                    continue
                if pos2.children_of and l_idx < len(pos2.children_of) and any(ch in ul_next for ch in pos2.children_of[l_idx][v.vid]):
                    continue
                x0, x1, y0, y1 = v.box
                # Clip box to Plate A or B side for clear leaf visualization
                ym_v = float(np.mean(v.quad_pts[:, 1]))
                yy0 = max(y0, ym2 + 0.002) if ym_v > ym2 else y0
                yy1 = min(y1, ym2 - 0.002) if ym_v < ym2 else y1
                if yy1 > yy0:
                    ax1.add_patch(mpatches.Rectangle((x0, yy0), x1 - x0, yy1 - yy0, fill=False, ec="white", lw=0.65, alpha=0.85))
        ax1.axhline(ym2, color=OI_VERMILION, lw=1.8, ls="-", label=f"Slit $y={ym2:.2f}$")
        ax1.set_title("Branch-Refined Plate A ($L=3$) vs. Coarse Plate B ($L=0$)")
        ax1.set_xlabel("$x$")
        ax1.set_ylabel("$y$")
        ax1.set_xlim(0.0, 2.0)
        ax1.set_ylim(0.0, 1.0)
        ax1.legend(loc="upper left", fontsize=7.5)
        fig.colorbar(sc, ax=ax1, fraction=0.045, pad=0.03)

        d4 = _VIZ_DATA["e4"]
        pos4, sp4, u4 = d4["poset"], d4["space"], d4["u"]
        xs4 = np.linspace(-1.0, 1.0, 81)
        ys4_top = np.linspace(1e-4, 1.0, 41)
        ys4_bot = np.linspace(-1.0, -1e-4, 41)
        X4t, Y4t, Z4t = _eval_2d_sample_grid(sp4, u4, xs4, ys4_top, "B", 0.0, n_comp=1)
        X4b, Y4b, Z4b = _eval_2d_sample_grid(sp4, u4, xs4, ys4_bot, "A", 0.0, n_comp=1)
        v4_all = np.concatenate([Z4t[~np.isnan(Z4t)], Z4b[~np.isnan(Z4b)]])
        levels_4 = np.linspace(float(np.min(v4_all)), float(np.max(v4_all)), 17)
        sc2 = ax2.contourf(X4t, Y4t, Z4t, levels=levels_4, cmap="viridis")
        ax2.contourf(X4b, Y4b, Z4b, levels=levels_4, cmap="viridis")
        for l_idx, gl_l in enumerate(pos4.levels):
            ul_next = set(d4["U_sets"][l_idx + 1]) if l_idx + 1 < len(d4["U_sets"]) else set()
            ul_cur = set(d4["U_sets"][l_idx])
            for v in gl_l.vertices:
                if v.vid not in ul_cur:
                    continue
                if l_idx < len(pos4.children_of) and any(ch in ul_next for ch in pos4.children_of[l_idx][v.vid]):
                    continue
                x0, x1, y0, y1 = v.box
                ax2.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=0.6, alpha=0.8))
        ax2.plot([-1.0, 0.0], [0.0, 0.0], color=OI_VERMILION, lw=2.2, label="Crack slit")
        ax2.set_title("Tip-Graded D-THB ($L=4$, $u=r^{1/2}\\sin(\\theta/2)$)")
        ax2.set_xlabel("$x$")
        ax2.set_ylabel("$y$")
        ax2.set_xlim(-1.0, 1.0)
        ax2.set_ylim(-1.0, 1.0)
        ax2.legend(loc="upper right", fontsize=7.5)
        fig.colorbar(sc2, ax=ax2, fraction=0.045, pad=0.03)
        fig.tight_layout()
        fig.savefig(FIGS_DIR / "fig_e2_adaptive_mesh.pdf", bbox_inches="tight")
        plt.close(fig)

    # 3. Gap-Uniform Convergence & Slit-Tip Adaptive Convergence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))
    colors = {1: OI_BLUE, 2: OI_VERMILION, 3: OI_GREEN}
    styles = {"1e-2h": "-", "1e-6h": "--", "0 (slit)": ":"}
    for s in all_res["e3"]["series"]:
        hs = [pt["h"] for pt in s["points"]]
        l2s = [pt["l2"] for pt in s["points"]]
        ax1.loglog(hs, l2s, marker="o", color=colors[s["p"]], linestyle=styles[s["gap"]], linewidth=1.8, markersize=5)
    # Clean dual legend (color = p with measured rates, linestyle = gap)
    rate_by_p = {
        p_val: [s["l2_rate"] for s in all_res["e3"]["series"] if s["p"] == p_val][-1]
        for p_val in (1, 2, 3)
    }
    deg_handles = [
        plt.Line2D([0], [0], color=colors[1], lw=2.0, label=f"$p=1$ (rate {rate_by_p[1]:.2f})"),
        plt.Line2D([0], [0], color=colors[2], lw=2.0, label=f"$p=2$ (rate {rate_by_p[2]:.2f})"),
        plt.Line2D([0], [0], color=colors[3], lw=2.0, label=f"$p=3$ (rate {rate_by_p[3]:.2f})"),
    ]
    gap_handles = [
        plt.Line2D([0], [0], color="black", ls="-", lw=1.6, label="$\\delta_{\\mathrm{gap}}=10^{-2}h$"),
        plt.Line2D([0], [0], color="black", ls="--", lw=1.6, label="$\\delta_{\\mathrm{gap}}=10^{-6}h$"),
        plt.Line2D([0], [0], color="black", ls=":", lw=1.8, label="$\\delta_{\\mathrm{gap}}=0$ (slit)"),
    ]
    leg1 = ax1.legend(handles=deg_handles, loc="lower right", fontsize=7.5, framealpha=0.9)
    ax1.add_artist(leg1)
    ax1.legend(handles=gap_handles, loc="upper left", fontsize=7.5, framealpha=0.9)
    ax1.set_xlabel("Mesh size $h$")
    ax1.set_ylabel("Relative $L^2(\\Omega)$ error")
    ax1.set_title("Gap-Uniform Convergence ($10^{-2}h$, $10^{-6}h$, $0$)")
    ax1.grid(True, which="both", alpha=0.3)

    e4 = all_res["e4"]
    u_dofs = [x["n_dof"] for x in e4["uniform"]]
    u_h1s = [x["h1"] for x in e4["uniform"]]
    a_dofs = [x["n_dof"] for x in e4["adaptive"]]
    a_h1s = [x["h1"] for x in e4["adaptive"]]
    ax2.loglog(u_dofs, u_h1s, marker="s", color=OI_ORANGE, linestyle="--", label=f"Uniform (slope $-{e4['uniform_dof_rate']:.2f}$)", linewidth=2.0)
    ax2.loglog(a_dofs, a_h1s, marker="o", color=OI_BLUE, linestyle="-", label=f"D-THB tip-graded (pre-asymp. $-{e4['adaptive_dof_rate']:.2f}$)", linewidth=2.0)
    # Asymptotic -p/d = -1.0 ceiling reference line anchored at L=1 (54, 0.336)
    ref_x = np.array([45.0, 140.0])
    ref_y = 0.28 * (ref_x / 45.0) ** (-1.0)
    ax2.loglog(ref_x, ref_y, color="#555555", linestyle=":", lw=1.5, label="Asymptotic 2D $p=2$ ceiling (slope $-1.00$)")
    ax2.set_xticks([40, 80, 150, 350, 700])
    ax2.xaxis.set_major_formatter(ScalarFormatter())
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel("Degrees of freedom $N_{\\mathrm{DOF}}$")
    ax2.set_ylabel("Relative $H^1(\\Omega)$ error")
    ax2.set_title("Slit-Tip Singular Solution ($r^{1/2}\\sin(\\theta/2)$)")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="lower left", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig_e3_e4.pdf", bbox_inches="tight")
    plt.close(fig)

    # 4. Small-Cut Conditioning & Thin-Wall Dichotomy
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
    e5a = all_res["e5"]["e5a"]
    eps = [r["eps"] for r in e5a]
    ax1.loglog(eps, [r["cond_unstab"] for r in e5a], marker="^", color=OI_VERMILION, ls="-", lw=2.0, label="Unstabilized")
    ax1.loglog(eps, [r["cond_ghost"] for r in e5a], marker="s", color=OI_ORANGE, ls="--", lw=2.0, label="$E_\\ell$-Ghost (full face)")
    ax1.loglog(eps, [r["cond_agfem"] for r in e5a], marker="o", color=OI_BLUE, ls="-", lw=2.0, label="$G_\\ell$-AgFEM ($\\eta_0=0.25$)")
    ax1.invert_xaxis()
    ax1.set_xlabel("Cut volume fraction $\\epsilon$ (rightmost column)")
    ax1.set_ylabel("Condition number $\\kappa(A)$")
    ax1.set_title("Small-Cut Conditioning Sweep ($p=2$)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=7.5)

    e5b = all_res["e5"]["e5b"]
    ths = [r["t_over_h"] for r in e5b]
    ax2.plot(ths, [100.0 * r["ghost_err"] for r in e5b], marker="s", color=OI_ORANGE, ls="--", lw=2.0, label="$E_\\ell$-Ghost (progressive stiffening)")
    ax2.plot(ths, [100.0 * r["cmr_err"] for r in e5b], marker="o", color=OI_GREEN, ls="-", lw=2.0, label="CMR local extension")
    ag_x = [r["t_over_h"] for r in e5b if r["agfem_root_ok"]]
    ag_y = [100.0 * r["agfem_err"] for r in e5b if r["agfem_root_ok"]]
    ax2.plot(ag_x, ag_y, marker="D", color=OI_BLUE, ls="-", lw=2.0, label="$G_\\ell$-AgFEM ($\\eta_0=0.65$)")
    ax2.axvspan(0.20, 0.65, color=OI_VERMILION, alpha=0.10, label="$V_L^{\\mathrm{root}}=\\emptyset$ (No AgFEM root)")
    ax2.invert_xaxis()
    ax2.set_xlabel("Wall thickness ratio $t/h$")
    ax2.set_ylabel("Tip deflection error (%)")
    ax2.set_title(r"Thin-Wall Dichotomy (Zero Uncut Cells for $t/h \leq 1$)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig_e5_stabilization.pdf", bbox_inches="tight")
    plt.close(fig)

    # 5. Single-Level Discrete Cohomology Graph & Topology Comparison
    if "e6" in _VIZ_DATA:
        fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.55))
        for ax, (dom_title, gl, exact, b_std, b_div, tag) in zip(axes, _VIZ_DATA["e6"]["cases"]):
            bx0, bx1, by0, by1 = gl.bbox
            # Draw domain geometry explicitly for clean vector contours on both box & custom_contains domains
            if tag is None:
                ax.add_patch(mpatches.Rectangle((0.0, 0.0), 4.0, 4.0, fc=OI_BLUE, alpha=0.18, ec="#333333", lw=1.0))
                ax.add_patch(mpatches.Rectangle((1.2, 1.2), 1.6, 1.6, fc="white", ec="#333333", lw=1.0))
            elif tag == "hole":
                ax.add_patch(mpatches.Rectangle((-1.0, -1.0), 2.0, 2.0, fc=OI_BLUE, alpha=0.18, ec="#333333", lw=1.0))
                ax.add_patch(mpatches.Circle((0.0, 0.0), 0.05, fc="white", ec=OI_VERMILION, lw=1.4, zorder=5))
            else:
                for v in gl.vertices:
                    for poly in v.polys:
                        ax.add_patch(mpatches.Polygon(poly, closed=True, fc=OI_BLUE, alpha=0.18, ec="#333333", lw=0.7))

            # Draw background Cartesian grid
            for i in range(gl.nx + 1):
                gx = bx0 + i * gl.hx
                ax.plot([gx, gx], [by0, by1], color="#888888", ls="--", lw=0.6, zorder=2)
            for j in range(gl.ny + 1):
                gy = by0 + j * gl.hy
                ax.plot([bx0, bx1], [gy, gy], color="#888888", ls="--", lw=0.6, zorder=2)

            # Plot Exact Graph G_0 centroids and edges
            cents = {v.vid: np.mean(v.quad_pts, axis=0) for v in gl.vertices}
            for e in gl.edges:
                cu, cv = cents[e.u], cents[e.v]
                ax.plot([cu[0], cv[0]], [cu[1], cv[1]], color=OI_BLUE, lw=1.35, alpha=0.85, zorder=3)
            c_arr = np.array(list(cents.values()))
            ax.scatter(c_arr[:, 0], c_arr[:, 1], color=OI_BLUE, s=14, zorder=4)

            if tag == "slit":
                ax.plot([2.8, 4.0], [2.0, 2.0], color=OI_VERMILION, lw=2.6, zorder=6)
                ax.plot(3.4, 2.0, marker="x", color=OI_VERMILION, ms=8, mew=2.0, zorder=7)
                ax.annotate(
                    "Slit severs loop",
                    xy=(3.4, 2.0),
                    xytext=(2.0, 2.0),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=OI_VERMILION,
                    arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.0),
                    zorder=8,
                )
            elif tag == "hole":
                ax.annotate(
                    "Sub-cell hole ($r=0.05$)\nfaces remain intact",
                    xy=(0.04, 0.04),
                    xytext=(0.0, 0.74),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=OI_VERMILION,
                    arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.0),
                    zorder=8,
                )

            pad = 0.06 * (bx1 - bx0)
            ax.set_xlim(bx0 - pad, bx1 + pad)
            ax.set_ylim(by0 - pad, by1 + pad)
            ax.set_aspect("equal")
            ax.set_title(dom_title)
            ax.set_xlabel(f"Exact $({exact[0]},{exact[1]})$ | Std $({b_std[0]},{b_std[1]})$ | Div $({b_div[0]},{b_div[1]})$", fontsize=8.0)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(FIGS_DIR / "fig_e6_cohomology.pdf", bbox_inches="tight")
        plt.close(fig)

    # 6. 3D Two-Plate Branch-Independent D-THB Elasticity
    if "e7" in _VIZ_DATA:
        from matplotlib.gridspec import GridSpec
        d7 = _VIZ_DATA["e7"]
        pos7, sp7, u7, z_mid, gap7 = d7["poset"], d7["space"], d7["u"], d7["z_mid"], d7["gap"]

        def _eval_3d_pts(pts: np.ndarray, plate: str) -> np.ndarray:
            out = np.zeros((len(pts), 3), dtype=float)
            gl3 = pos7.levels[-1]
            for idx, pt in enumerate(pts):
                px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
                for v in gl3.vertices:
                    if plate == "A" and v.sub_box[5] > z_mid + 1e-12:
                        continue
                    if plate == "B" and v.sub_box[4] < z_mid - 1e-12:
                        continue
                    x0, x1, y0, y1, z0, z1 = v.sub_box
                    if x0 - 1e-11 <= px <= x1 + 1e-11 and y0 - 1e-11 <= py <= y1 + 1e-11 and z0 - 1e-11 <= pz <= z1 + 1e-11:
                        ids, [N] = sp7.eval_on_vertex(v.vid, pt.reshape(1, 3), max_deriv=0)
                        for cp in range(3):
                            out[idx, cp] = float((N @ u7[3 * ids + cp])[0])
                        break
            return out

        fig = plt.figure(figsize=(11.0, 4.1))
        gs = GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.05, 1.0], hspace=0.45, wspace=0.28)
        ax3d = fig.add_subplot(gs[:, 0], projection="3d")
        ax_xz = fig.add_subplot(gs[0, 1])
        ax_line = fig.add_subplot(gs[1, 1])

        xs3 = np.linspace(0.0, 2.0, 25)
        ys3 = np.linspace(0.0, 0.5, 9)
        X3, Y3 = np.meshgrid(xs3, ys3, indexing="xy")

        zA_top = z_mid - 0.5 * gap7
        zB_top = 0.5
        zB_bot = z_mid + 0.5 * gap7

        pts_A = np.column_stack([X3.ravel(), Y3.ravel(), np.full(X3.size, zA_top)])
        disp_A = _eval_3d_pts(pts_A, "A")
        max_uz = max(1e-12, float(np.max(np.abs(disp_A[:, 2]))))
        amp3 = 0.085 / max_uz
        dA = disp_A.reshape(X3.shape + (3,))

        pts_B = np.column_stack([X3.ravel(), Y3.ravel(), np.full(X3.size, zB_top)])
        disp_B = _eval_3d_pts(pts_B, "B").reshape(X3.shape + (3,))

        # Plot deformed Plate A surface + flat Plate B surface above
        ax3d.plot_surface(
            X3 + amp3 * dA[:, :, 0],
            Y3 + amp3 * dA[:, :, 1],
            zA_top + amp3 * dA[:, :, 2],
            color=OI_BLUE, alpha=0.58, edgecolor="#114477", linewidth=0.35, rstride=2, cstride=3,
        )
        # Undeformed Plate A reference edges
        ax3d.plot([0, 2, 2, 0, 0], [0, 0, 0.5, 0.5, 0], [zA_top]*5, color="#777777", ls="--", lw=0.8)
        ax3d.plot_surface(
            X3 + amp3 * disp_B[:, :, 0],
            Y3 + amp3 * disp_B[:, :, 1],
            zB_top + amp3 * disp_B[:, :, 2],
            color=OI_ORANGE, alpha=0.45, edgecolor="#996600", linewidth=0.35, rstride=2, cstride=3,
        )
        # Show vertical corner edges of Plate B cleanly
        for cx in (0.0, 2.0):
            for cy in (0.0, 0.5):
                ax3d.plot([cx, cx], [cy, cy], [zB_bot, zB_top], color="#996600", lw=0.7, alpha=0.7)
        p_handles = [
            mpatches.Patch(facecolor=OI_BLUE, alpha=0.65, label="Plate A ($L=1$ for $x \\geq 1$, loaded)"),
            mpatches.Patch(facecolor=OI_ORANGE, alpha=0.55, label="Plate B ($L=0$, unloaded, $0$ leak)"),
        ]
        ax3d.legend(handles=p_handles, loc="upper left", fontsize=7.5)
        ax3d.set_xlabel("$x$")
        ax3d.set_ylabel("$y$")
        ax3d.set_zlabel("$z$")
        ax3d.set_xlim(0.0, 2.0)
        ax3d.set_ylim(0.0, 0.5)
        ax3d.set_zlim(-0.10, 0.56)
        ax3d.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax3d.set_yticks([0.0, 0.25, 0.5])
        ax3d.set_zticks([0.0, 0.25, 0.5])
        ax3d.view_init(elev=22, azim=-58)
        ax3d.set_title("3D Deformed Assembly ($p=2$, $\\delta_{\\mathrm{gap}}=10^{-6}h_0$)")

        # Right top: x-z cross-section showing active hierarchical leaf cells vs off-dyadic slit z_mid=0.23
        u1_set = set(d7["U1_branch"])
        # Coarse L=0 Plate B cells (all x in [0,2], z in [z_mid, 0.5]) and Plate A x in [0,1]
        for ix in range(4):
            x0 = ix * 0.5
            # Plate B always L=0
            ax_xz.add_patch(mpatches.Rectangle((x0, zB_bot), 0.5, 0.5 - zB_bot, fc=OI_ORANGE, alpha=0.22, ec="#8C510A", lw=0.9))
            if ix < 2:
                ax_xz.add_patch(mpatches.Rectangle((x0, 0.0), 0.5, zA_top, fc=OI_BLUE, alpha=0.22, ec="#004488", lw=0.9))
        # Plate A L=1 refined cells for x >= 1.0 (off-dyadic z=0.23 inside child cell [0,0.25])
        for v in pos7.levels[1].vertices:
            if v.vid in u1_set and v.cell_ijk[1] == 0:
                x0, x1, _, _, z0, z1 = v.sub_box
                ax_xz.add_patch(mpatches.Rectangle((x0, z0), x1 - x0, z1 - z0, fc=OI_BLUE, alpha=0.35, ec="white", lw=0.9))
                ax_xz.add_patch(mpatches.Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec="#004488", lw=0.7))
        ax_xz.axhline(0.25, color="#555555", ls="--", lw=1.0, label="Dyadic plane $z=0.25$")
        ax_xz.axhline(z_mid, color=OI_VERMILION, ls="-", lw=2.0, label=f"Off-dyadic slit $z_{{\\mathrm{{mid}}}}={z_mid:.2f}$")
        ax_xz.set_xlim(0.0, 2.0)
        ax_xz.set_ylim(0.0, 0.5)
        ax_xz.set_ylabel("$z$")
        ax_xz.set_title("Active Leaf Partition ($x$\u2013$z$ Slice, 25% DOF Savings)")
        ax_xz.legend(loc="upper left", fontsize=7.0, ncol=2)

        # Right bottom: centerline vertical deflection u_z(x, 0.25) on Plate A vs Plate B
        xs_line = np.linspace(0.0, 2.0, 41)
        pts_la = np.column_stack([xs_line, np.full_like(xs_line, 0.25), np.full_like(xs_line, 0.5 * zA_top)])
        pts_lb = np.column_stack([xs_line, np.full_like(xs_line, 0.25), np.full_like(xs_line, 0.5 * (zB_bot + 0.5))])
        uz_a = _eval_3d_pts(pts_la, "A")[:, 2]
        uz_b = _eval_3d_pts(pts_lb, "B")[:, 2]
        ax_line.plot(xs_line, uz_a, color=OI_BLUE, lw=2.0, label="Plate A ($u_z$ bends downward)")
        ax_line.plot(xs_line, uz_b, color=OI_ORANGE, lw=2.0, ls="--", label="Plate B ($u_z \\equiv 0$, decoupled)")
        ax_line.set_xlim(0.0, 2.0)
        ax_line.set_xlabel("$x$")
        ax_line.set_ylabel("$u_z(x, 0.25)$")
        ax_line.grid(True, alpha=0.3)
        ax_line.legend(loc="lower left", fontsize=7.2)

        fig.savefig(FIGS_DIR / "fig_e7_3d_plates.pdf", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    res = {
        "e1": run_e1(),
        "e2": run_e2(),
        "e3": run_e3(),
        "e4": run_e4(),
        "e5": run_e5(),
        "e6": run_e6(),
        "e7": run_e7(),
    }
    write_outputs(res)
    for k, v in res.items():
        print(f"=== {k.upper()} ===")
        print(json.dumps(v, indent=2)[:1200])


if __name__ == "__main__":
    main()
