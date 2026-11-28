# Model Comparison

| Model | Size MB | Train time s | Predict ms | Train acc % | Val acc % | Gap % | Eligible | Status |
|---|---|---|---|---|---|---|---|---|
| KNN | 1.2776 | 0.0194 | 1.9481 | 100.0 | 99.99 | 0.01 | Yes | finalist_runner_up |
| Decision Tree | 0.0026 | 0.0167 | 1.0662 | 100.0 | 99.99 | 0.01 | Yes | champion |
| SVM | 0.1044 | 0.5756 | 0.9926 | 99.97 | 99.97 | -0.0 | Yes | finalist_runner_up |
| Gaussian NB | 0.0019 | 0.0064 | 1.1516 | 95.05 | 95.03 | 0.02 | Yes | eligible_but_below_accuracy_tolerance |
| Random Forest | 0.1884 | 0.9816 | 48.614 | 99.97 | 99.97 | -0.0 | Yes | finalist_runner_up |
| Gradient Boosting | 0.2467 | 0.929 | 1.2648 | 100.0 | 99.99 | 0.01 | Yes | finalist_runner_up |

**Champion:** Decision Tree
