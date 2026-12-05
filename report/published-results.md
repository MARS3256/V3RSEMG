# Published results (skip these — already in papers)

Only the **gaps** (our method, and per-dataset π³/DA3 on UseGeo) need running. Numbers below are from the cited papers; treat as the comparison bar.

## 7-Scenes (the "other" dataset)
| Model | AUC@3° ↑ | AUC@30° ↑ | AbsRel ↓ | δ1.25 ↑ | ATE ↓ | Chamfer sparse/dense ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| **VGGT** | 10.9 | 74.4 | 0.073 | 91.9 | 0.124 | 0.050 / 0.024 |
| **π³ (Pi3)** | 13.3 | 77.0 | 0.068 | 92.8 | 0.088 | 0.061 / 0.019 |
| **DA3** | 18.7 | 78.2 | 0.063 | 93.0 | — | — |
| **Ours (M4+Δ2)** | run | run | run | run | run | run |

Sources: VGGT-Ω reproduction (github.com/facebookresearch/vggt-omega `reproduction.md`); π³ (ICLR 2026, arXiv 2507.13347) Table 2/8; Eco3R (arXiv 2611.18099) Table S7; VGGT-Ω (arXiv 2605.15195) Table 1.

## UseGeo (drone dataset #1)
| Model | CD-S ↓ | ATE-S ↓ | ATE-I ↓ | AbsRel ↓ | Ray ↓ | CD ↓ | ATE ↓ | Rot ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| **VGGT** (zero-shot) | 1.61 | 8.32 | 3.36 | 0.042 | 6.23 | 2.70 | 54.29 | 11.60 |
| **π³** (avg over 4 UAV sets) | — | — | — | 0.036 | 8.67 | 2.86 | 60.39 | 11.41 |
| **DA3** (avg over 4 UAV sets) | — | — | — | 0.037 | 6.58 | 2.94 | 56.21 | 14.79 |
| **Ours (M4+Δ2)** | run | run | run | run | run | run | run | run |

Source: UAVFF3D (arXiv 2605.17942) Table 3 (VGGT UseGeo per-dataset) + Table 4 (4-UAV average). π³/DA3 UseGeo per-dataset not published → run.

## Drone dataset #2
**UAVFF3D** is on **Baidu Netdisk** (extraction code 1234) — not HTTP-downloadable from Kaggle. Manual download required; UseGeo is the reliable drone benchmark. (If you download UAVFF3D manually and upload as a Kaggle dataset, add a loader.)

## Cells to run (the gaps)
- `ours:7scenes:chess` (in progress)
- `ours:usegeo:1`
- `pi3:usegeo:1`
- `da3:usegeo:1`

All other (VGGT/π³/DA3 on 7-Scenes; VGGT on UseGeo) are **skipped** — published above.