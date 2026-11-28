# Diversified Truncated Hierarchical B-Splines on Exact Cell-Component Graphs for Thin-Gap and Branched Immersed Isogeometric Analysis

Reproducible solver modules, unit tests, and benchmark generators accompanying the manuscript:

> **Diversified Truncated Hierarchical B-Splines on Exact Cell-Component Graphs for Thin-Gap and Branched Immersed Isogeometric Analysis**  
> Guilherme H. da Silva, Arcanjo Lenzi  
> Department of Mechanical Engineering, Universidade Federal de Santa Catarina (UFSC), Florianópolis, SC, Brazil

Companion exterior-calculus repository: [`dshguilherme/dthb-iga-exterior-calculus`](https://github.com/dshguilherme/dthb-iga-exterior-calculus).

## Repository Layout

- `sim/exact_graph.py`: Exact 2D and 3D cell-component graph posets $(G_\ell, \pi_\ell)$, face-measure connectivity checks, and voxel-graph comparison baseline.
- `sim/dthb.py`: Split-then-Truncate diversified THB-spline (D-THB) construction, branch-selective hierarchy masks, and Truncate-then-Split (TTS) comparison builder.
- `sim/stabilization.py`: Topology-aware Nitsche weak forms, graph-restricted full-face ghost penalties, $G_L$-AgFEM discrete extension, and Chu–Martin–Reif (CMR) thin-wall extension.
- `sim/de_rham_preview.py`: Single-level diversified discrete de Rham verification on resolved slits and holes.
- `sim/experiments.py`: Reproducible benchmark suite (`E1`–`E7`) writing JSON summaries under `results/` and LaTeX tables/figures under `paper1/generated/`.
- `sim/tests/test_dthb_math.py`: Mathematical property verification suite (partition of unity, linear independence, nestedness, ghost-penalty coercivity, and de Rham exactness).
- `results/`: Archived JSON benchmark outputs (`e1.json`–`e7.json`) and `INTERPRETATION.md`.

## Installation and Verification

```bash
pip install -e ".[dev]"
pytest -q
```

To regenerate all seven benchmark JSON datasets (`E1`–`E7`), tables, and figures:

```bash
python -m sim.experiments
```

## Funding Acknowledgement

This study was financed in part by the Coordenação de Aperfeiçoamento de Pessoal de Nível Superior – Brasil (CAPES) – Finance Code 001 (PROEX).

## License

Released under the [MIT License](LICENSE).
