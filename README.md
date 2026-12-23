# Code for "Too Narrow to Spread: Shortcut Detectability and Geodesic Repair in Geometric Graphs via Threshold Cascades"

Python 3.10; numpy, scipy, pandas, scikit-learn, Pillow; umap-learn (Section 6.5); POT, networkx, networkit, GraphRicciCurvature 0.4.5 (ORC-ManL runs).

| File | What it does | Paper |
|---|---|---|
| bm_lib.py | cascades (`casc`), edge gaps (`gap`), Jaccard overlap, graph construction | all |
| explib.py | dataset loaders, ground truth, pruning, Isomap/diffusion/UMAP, metrics | Sec. 6 |
| runexp.py | equal-budget comparison on shapes and real data (270 graphs) | Sec. 6.5 |
| rerun.py | rerun with reference-based cut-off and alarm levels (39 references) | Sec. 6.5 |
| split.py | separate-reference recount | Sec. 6.3, 6.5 |
| confirm_wifi.py | confirmation study code for the Wi-Fi floors | Sec. 6.3 |
| sens.py | sensitivity to theta, k, sources, lambda percentile | Appendix (Sensitivity) |
| flower.py | natural shortcuts on rotated views of the scikit-learn dahlia photo | Sec. 6.5, Table "flower" |
| orc_batch.py, orc_tune.py | released ORC-ManL code on our graphs (default and retuned restoration) | Sec. 6.4 |
| torus_knn.py | radius vs k-nearest-neighbour graphs on the torus | Sec. 6.1 |

ORC-ManL: clone https://github.com/TristanSaidi/orcml into `.cache/orcml_src/orcml-main`. Our scripts stub two GraphRicciCurvature helpers used only for Ricci flow and add a no-op `Logger.trace`; the pruning code is unchanged.

Data: pancreas and dentate gyrus from the scVelo notebooks; NCEP air temperature (xarray tutorial `air_temperature`); UJIIndoorLoc training file; Kang et al. (GSE96583) control PBMCs; RoBERTa activations from spaCy en_core_web_trf 3.7.3. Seeds are fixed in each script.
