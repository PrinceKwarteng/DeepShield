# Corrected ASVspoof 2019 LA Development Validation

**Positive class:** FAKE / SPOOF

**Negative class:** REAL / BONA-FIDE

The original validation evidence is preserved. This additive package corrects semantic class orientation; it is not an independent external test and does not authorize deployment.

| Metric | SVM | Random Forest |
|---|---:|---:|
| Accuracy | 0.9807 | 0.9602 |
| Macro precision | 0.9443 | 0.9433 |
| Macro recall | 0.9517 | 0.8306 |
| Macro F1 | 0.9480 | 0.8766 |
| Weighted precision | 0.9809 | 0.9591 |
| Weighted recall | 0.9807 | 0.9602 |
| Weighted F1 | 0.9808 | 0.9573 |
| ROC-AUC | 0.9954 | 0.9870 |
| Average Precision | 0.9995 | 0.9985 |
| Real precision | 0.8983 | 0.9235 |
| Real recall | 0.9152 | 0.6676 |
| Real F1 | 0.9067 | 0.7749 |
| Fake precision | 0.9903 | 0.9632 |
| Fake recall | 0.9882 | 0.9937 |
| Fake F1 | 0.9892 | 0.9782 |
| TN | 2332 | 1701 |
| FP | 216 | 847 |
| FN | 264 | 141 |
| TP | 22032 | 22155 |
| Fake false-negative rate | 0.0118 | 0.0063 |
| Real false-positive rate | 0.0848 | 0.3324 |
| Validation inference/evaluation seconds | 444.912749 | 1.598320 |
| Training time | NOT AVAILABLE | NOT AVAILABLE |
| Artifact bytes | 24131562 | 34904660 |
| Artifact SHA-256 | 5b044c521d2c12ae0064cec70dade130be572f2da36833e3e3853375715bdb5e | 652d5b5809f4110d6f678eefeb2040d95700536af8222c41ce12acf53d887dab |

## Security and business interpretation

Random Forest has the lower fake false-negative count and therefore the higher spoof recall. However, it flags substantially more real audio as fake, creating much greater legitimate-user friction and operational review burden.

SVM retains high spoof recall while providing materially better real recall, macro F1, and overall error balance. Considering both fraud acceptance risk and legitimate-customer burden, **RECOMMENDED FOR PRODUCTION REVIEW: SVM**.

This recommendation is not deployment authorization. Thresholds were not tuned and neither candidate was modified or refitted.

**VALIDATION BASIS:** ASVspoof 2019 LA DEVELOPMENT

**INDEPENDENT EXTERNAL TEST:** NOT YET PERFORMED

**PRODUCTION MODEL:** NOT YET DEPLOYED
