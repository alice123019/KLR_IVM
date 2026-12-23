# When do kernel classifiers help?

**A simulation study in R by Ziwei Tian.** I compared logistic regression, a radial support vector machine (SVM), kernel logistic regression (KLR) and an import vector machine (IVM) on three binary classification problems.

Across ten draws, linear logistic regression had the lowest mean test error on the overlapping clouds. On rings it missed nearly half the labels, while the three nonlinear models each missed about 6–7%. The difference between the two kernel logistic models was small even though IVM used only eight centers.

**Explore the boundary.** Download [the interactive example](docs/index.html) and open it in a browser. Switch between 2, 4, 8, 16 and all 64 centers, then select the test set to see each misclassification. The file works offline.

![Test error for the four models on clouds, moons and rings. Each dot is one simulation and diamonds mark mean errors.](figures/test-error.png)

| Mean test error | Logistic | SVM | KLR · 64 centers | IVM · 8 centers |
|---|---:|---:|---:|---:|
| Clouds | 15.25% | 16.40% | 16.65% | 16.05% |
| Moons | 14.05% | 6.60% | 6.33% | 6.93% |
| Rings | 49.52% | 7.05% | 6.42% | 6.68% |

The simulation keeps the class proportions balanced. A straight line can separate much of the two clouds, but it cannot enclose an inner ring. The curved boundaries improve classification on that geometry. Differences of a few tenths of a percentage point are small compared with variation across draws.

## Reproduce the comparison

Use version 0.2.0 of the [companion R package](https://github.com/alice123019/KLR.IVM). Put both directories side by side. From this directory, run the following commands in a terminal. Skip the first command if `e1071` is already installed.

```sh
Rscript -e 'install.packages("e1071", repos = "https://cloud.r-project.org")'
R CMD INSTALL ../KLR.IVM
Rscript --vanilla scripts/reproduce.R
Rscript --vanilla scripts/build-page.R
```

The scripts write [120 trial records](results/trials.csv), [means and standard deviations](results/summary.csv), the [figure](figures/test-error.png) and the [interactive example](docs/index.html). They need no downloaded dataset. The reference run used R 4.5.2 and e1071 1.7.17. Optional `ragg` affects the PNG renderer only. Small numerical differences are possible across platforms.

## Study design

1. [Generate](scripts/simulate.R) 64 training and 400 independent test observations per shape for each seed from 615 to 624. The seed resets at each shape. Every method sees exactly the same rows within a trial.
2. Fit a logistic model with an intercept and two linear terms. Use an unscaled radial SVM with cost 1. Match its RBF width to KLR and IVM using `gamma = 1 / (2 * 0.45)`. Both kernel logistic models use `lambda = 0.005` and `sigma2 = 0.45`. IVM selects eight centers from all training rows.
3. Classify probabilities at 0.5 and use the SVM's predicted class. Count disagreements with the held-out labels, then [summarize](scripts/reproduce.R) by shape and model. The [plot](scripts/plot.R) shows all ten draws, with training examples from seed 615.

Settings are fixed across shapes. This small experiment does not estimate the performance of optimally tuned models or establish how they perform on clinical data.

## What I contributed

For my University of Michigan BIOSTAT 615 project in 2022, I implemented KLR and forward import vector selection in R, wrote the four kernel options, and designed experiments with clouds, moons and circles. The SVM uses `e1071` and ordinary logistic regression uses `stats::glm`.

The [2022 files](archive/2022/) preserve the course work. The 2026 version uses a corrected [package implementation](https://github.com/alice123019/KLR.IVM), separate training and test draws, automated checks and regenerated results. The new scripts and visualizations were prepared with coding-assistant support. Use the commands above for replication.
