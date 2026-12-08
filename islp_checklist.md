# An Introduction to Statistical Learning (ISLP) — Chapter TL;DR & Key Concepts

A concise reference guide summarising the core intuition, mathematical takeaways, and Python tools for all 13 chapters of *An Introduction to Statistical Learning with Applications in Python*.

---

## 3-Month Study & Lab Checklist (Dec 14, 2026 – Mar 14, 2027)

### Part I: Foundations (Weeks 1–4)
- [ ] **Week 1 (Dec 14–20):** Ch 1–2 — Read Introduction & Statistical Learning
- [ ] **Week 1 (Dec 14–20):** Ch 2 — Run `Ch02-statlearn-lab.ipynb` & complete exercises *(NumPy, pandas, plotting, bias-variance)*
- [ ] **Week 2 (Dec 21–27):** Ch 3 — Read Linear Regression & run `Ch03-linreg-lab.ipynb`
- [ ] **Week 2 (Dec 21–27):** Ch 3 — Complete Linear Regression exercises *(Diagnostics, interactions, non-linear terms)*
- [ ] **Week 3 (Dec 28–Jan 3):** Ch 4 — Read Classification & run `Ch04-classification-lab.ipynb`
- [ ] **Week 3 (Dec 28–Jan 3):** Ch 4 — Complete Classification exercises *(Logistic regression, LDA/QDA, Naive Bayes, KNN)*
- [ ] **Week 4 (Jan 4–10):** Ch 5 — Read Resampling Methods & run `Ch05-resample-lab.ipynb`
- [ ] **Week 4 (Jan 4–10):** Ch 5 — Complete Resampling exercises *(LOOCV, k-fold CV, bootstrap)*

### Part II: Beyond Least Squares (Weeks 5–8)
- [ ] **Week 5 (Jan 11–17):** Ch 6 — Read Model Selection & run `Ch06-varselect-lab.ipynb`
- [ ] **Week 5 (Jan 11–17):** Ch 6 — Complete Model Selection & Regularization exercises *(Subset selection, Ridge, Lasso, PCR/PLS)*
- [ ] **Week 6 (Jan 18–24):** Ch 7 — Read Moving Beyond Linearity & run `Ch07-nonlin-lab.ipynb`
- [ ] **Week 6 (Jan 18–24):** Ch 7 — Complete Non-Linear Modeling exercises *(Polynomials, splines, local regression, GAMs)*
- [ ] **Week 7 (Jan 25–31):** Ch 8 — Read Tree-Based Methods & run `Ch08-baggboost-lab.ipynb`
- [ ] **Week 7 (Jan 25–31):** Ch 8 — Complete Tree-Based Methods exercises *(Pruning, bagging, random forests, boosting, BART)*
- [ ] **Week 8 (Feb 1–7):** Ch 9 — Read Support Vector Machines & run `Ch09-svm-lab.ipynb`
- [ ] **Week 8 (Feb 1–7):** Ch 9 — Complete SVM exercises *(Hyperplanes, radial & polynomial kernels)*

### Part III: Deep Learning & Modern Topics (Weeks 9–13)
- [ ] **Week 9 (Feb 8–14):** Ch 10 — Install PyTorch packages (`torch`, `torchvision`, `pytorch_lightning`) & read Deep Learning
- [ ] **Week 9 (Feb 8–14):** Ch 10 — Run `Ch10-deeplearning-lab.ipynb` *(MLPs, CNNs, pretrained ResNet, RNNs)*
- [ ] **Week 10 (Feb 15–21):** Ch 10 — Complete Deep Learning exercises
- [ ] **Week 11 (Feb 22–28):** Ch 11 — Read Survival Analysis & run `Ch11-surv-lab.ipynb`
- [ ] **Week 11 (Feb 22–28):** Ch 11 — Complete Survival Analysis exercises *(Censoring, Kaplan-Meier, Cox proportional hazards)*
- [ ] **Week 12 (Mar 1–7):** Ch 12 — Read Unsupervised Learning & run `Ch12-unsup-lab.ipynb`
- [ ] **Week 12 (Mar 1–7):** Ch 12 — Complete Unsupervised Learning exercises *(PCA, matrix completion, k-means, hierarchical clustering)*
- [ ] **Week 13 (Mar 8–14):** Ch 13 — Read Multiple Testing & run `Ch13-multiple-lab.ipynb`
- [ ] **Week 13 (Mar 8–14):** Ch 13 — Complete Multiple Testing exercises *(FWER, FDR, Benjamini-Hochberg)*

---

## Chapter 1: Introduction
* **TL;DR:** Sets the stage for statistical learning by introducing the canonical problem types (regression, classification, and clustering) and the foundational datasets used throughout the book (`Wage`, `Smarket`, `NCI60`).
* **Key Concepts:**
  * **Supervised vs. Unsupervised Learning:** Predicting an output $Y$ from inputs $X$ versus discovering structure in $X$ without a response variable.
  * **Regression vs. Classification:** Quantitative (continuous) responses versus qualitative (categorical) responses.
  * **History & Notation:** Matrix/vector conventions ($n$ observations, $p$ predictors) used across the text.

---

## Chapter 2: Statistical Learning
* **TL;DR:** Defines what it means to estimate an unknown function $f(X)$ and explains why overly flexible models overfit noise while overly rigid models miss true signal.
* **Key Concepts:**
  * **Prediction vs. Inference:** Optimizing accuracy of $\hat{Y}$ as a black box versus understanding how specific predictors $X_j$ affect $Y$.
  * **Parametric vs. Non-Parametric Methods:** Assuming a functional form for $f$ (e.g., linear) versus estimating $f$ smoothly without strong structural assumptions.
  * **Reducible vs. Irreducible Error:** $\text{E}(Y - \hat{Y})^2 = [f(X) - \hat{f}(X)]^2 + \text{Var}(\epsilon)$.
  * **The Bias-Variance Trade-Off:** $\text{E}(y_0 - \hat{f}(x_0))^2 = \text{Var}(\hat{f}(x_0)) + [\text{Bias}(\hat{f}(x_0))]^2 + \text{Var}(\epsilon)$. More flexible models lower bias but increase variance.
  * **K-Nearest Neighbors (KNN) & Bayes Classifier:** The theoretical gold-standard decision boundary versus a non-parametric local approximation.

---

## Chapter 3: Linear Regression
* **TL;DR:** Covers simple and multiple linear regression—the foundational workhorse for modeling quantitative responses—along with hypothesis testing, interaction effects, and model diagnostics.
* **Key Concepts:**
  * **Ordinary Least Squares (OLS):** Estimating coefficients $\hat{\beta}_0, \dots, \hat{\beta}_p$ by minimizing the Residual Sum of Squares ($\text{RSS}$).
  * **Statistical Significance & Fit:** Interpreting standard errors, $t$-statistics, $p$-values, the $F$-statistic (for joint significance), Residual Standard Error ($\text{RSE}$), and $R^2$.
  * **Qualitative Predictors & Interactions:** Encoding dummy variables and adding interaction terms ($X_1 \times X_2$) to relax the additive assumption.
  * **Regression Diagnostics:** Identifying non-linearity, correlation of error terms, heteroscedasticity (funnel-shaped residual plots), outliers, high-leverage points, and collinearity ($\text{VIF}$).

---

## Chapter 4: Classification
* **TL;DR:** Introduces models that predict class probabilities for categorical responses, comparing discriminative approaches (logistic regression) with generative approaches (LDA, QDA, Naive Bayes).
* **Key Concepts:**
  * **Logistic Regression:** Modeling log-odds via the sigmoid function $\log\left(\frac{p(X)}{1 - p(X)}\right) = \beta_0 + \beta_1 X$, fitted via Maximum Likelihood.
  * **Generative Classifiers (LDA, QDA, Naive Bayes):** Using Bayes' theorem $\Pr(Y=k|X=x)$ by modeling class-conditional densities $f_k(x)$ under shared covariance (LDA), class-specific covariance (QDA), or conditional independence of features (Naive Bayes).
  * **Evaluation Metrics:** Confusion matrices, sensitivity (recall), specificity, precision, ROC curves, and AUC—especially critical under class imbalance.
  * **Generalized Linear Models (GLMs) & Poisson Regression:** Extending linear predictors to count data using log link functions.

---

## Chapter 5: Resampling Methods
* **TL;DR:** Explains how to reuse training data to estimate test error rates (cross-validation) and quantify the uncertainty of parameter estimates (the bootstrap) without needing a separate test set.
* **Key Concepts:**
  * **Validation Set Approach:** Simple train/validation split; suffers from high variance and overestimates test error due to smaller training size.
  * **Leave-One-Out Cross-Validation (LOOCV):** Training on $n-1$ observations repeatedly; low bias, deterministic, but high variance and computationally expensive for general models.
  * **$k$-Fold Cross-Validation:** Splitting data into $k$ folds (typically $k=5$ or $10$) to balance the bias-variance trade-off in test error estimation.
  * **Data Leakage Warning:** Any preprocessing (scaling, feature selection) must be performed *inside* each cross-validation fold.
  * **The Bootstrap:** Sampling $n$ observations *with replacement* $B$ times to estimate standard errors and confidence intervals for complex statistics.

---

## Chapter 6: Linear Model Selection and Regularization
* **TL;DR:** Improves upon standard OLS by reducing variance and improving interpretability when $p$ is large (or $p > n$) through subset selection, coefficient shrinkage, and dimension reduction.
* **Key Concepts:**
  * **Subset Selection:** Best subset, forward stepwise, and backward stepwise selection evaluated via $C_p$, $\text{AIC}$, $\text{BIC}$, Adjusted $R^2$, or cross-validation.
  * **Ridge Regression ($\ell_2$ penalty):** Minimizes $\text{RSS} + \lambda \sum_{j=1}^p \beta_j^2$; shrinks coefficients toward zero without setting them exactly to zero.
  * **The Lasso ($\ell_1$ penalty):** Minimizes $\text{RSS} + \lambda \sum_{j=1}^p |\beta_j|$; performs continuous shrinkage *and* automatic variable selection (sparse models).
  * **Dimension Reduction (PCR & PLS):** Projecting predictors into $M < p$ linear combinations via unsupervised Principal Components Regression or supervised Partial Least Squares.

---

## Chapter 7: Moving Beyond Linearity
* **TL;DR:** Relaxes the global linearity assumption while retaining high interpretability by fitting piecewise polynomials, smooth splines, and additive functions of individual predictors.
* **Key Concepts:**
  * **Polynomial Regression & Step Functions:** Extending linear models with powers of $X$ or indicator functions over binned intervals.
  * **Regression & Natural Splines:** Piecewise cubic polynomials joined smoothly at knots, with boundary linearity constraints (natural splines) to curb edge variance.
  * **Smoothing Splines:** Minimizing $\text{RSS} + \lambda \int g''(t)^2 dt$ using all unique $x_i$ as knots, tuned via effective degrees of freedom.
  * **Local Regression (LOESS):** Fitting weighted linear regressions locally around each target point $x_0$.
  * **Generalized Additive Models (GAMs):** Modeling $Y = \beta_0 + \sum_{j=1}^p f_j(X_j) + \epsilon$, allowing separate non-linear functions per feature while preserving additivity.

---

## Chapter 8: Tree-Based Methods
* **TL;DR:** Covers decision trees that recursively partition feature space into rectangular regions, and shows how combining many trees via bagging, random forests, boosting, and BART produces top-tier tabular predictors.
* **Key Concepts:**
  * **CART & Cost-Complexity Pruning:** Growing deep trees using Gini index, cross-entropy, or $\text{RSS}$, then pruning back with penalty parameter $\alpha$ to prevent overfitting.
  * **Bagging (Bootstrap Aggregation):** Averaging predictions across $B$ trees grown on bootstrap samples to dramatically reduce variance.
  * **Random Forests:** Decorrelating bagged trees by restricting each split to a random subset of $m \approx \sqrt{p}$ (or $p/3$) predictors.
  * **Gradient Boosting:** Growing trees *sequentially*, where each shallow tree fits the residuals (gradients) of the current ensemble, controlled by learning rate $\lambda$ and tree depth $d$.
  * **BART (Bayesian Additive Regression Trees):** Combining ensemble tree iterations with random perturbations and Bayesian posterior sampling.

---

## Chapter 9: Support Vector Machines
* **TL;DR:** Develops geometric classifiers that separate classes with the widest possible margin and use kernel functions to efficiently find non-linear boundaries in high-dimensional spaces.
* **Key Concepts:**
  * **Maximal Margin & Support Vector Classifiers:** Finding the separating hyperplane with the largest margin, governed solely by boundary observations (*support vectors*) and a soft-margin budget $C$.
  * **The Kernel Trick:** Computing inner products in enlarged feature spaces via polynomial or Radial Basis Function (RBF) kernels $K(x_i, x_{i'}) = \exp(-\gamma \|x_i - x_{i'}\|^2)$ without explicitly transforming coordinates.
  * **Multi-Class SVMs:** Extending binary SVMs via One-Versus-One (OVO) and One-Versus-All (OVA) strategies.
  * **Connection to Hinge Loss:** Viewing SVMs as minimizing penalized hinge loss, closely related to $\ell_2$-penalized logistic regression.

---

## Chapter 10: Deep Learning
* **TL;DR:** Introduces multi-layer neural networks trained via backpropagation and stochastic gradient descent, along with specialized architectures for images (CNNs) and sequences (RNNs).
* **Key Concepts:**
  * **Feedforward Networks (MLPs):** Stacking linear transformations and non-linear activations ($\text{ReLU}$, $\text{softmax}$) to learn hierarchical representations.
  * **Convolutional Neural Networks (CNNs):** Exploiting spatial structure in images through local receptive fields, weight sharing (filters), pooling layers, and data augmentation.
  * **Recurrent Neural Networks (RNNs & LSTMs):** Processing sequential and time-series data by maintaining a hidden state across time steps.
  * **Training & Regularization:** Backpropagation, Stochastic Gradient Descent (SGD), mini-batches, dropout, weight decay ($\ell_2$), early stopping, and double descent.

---

## Chapter 11: Survival Analysis and Censored Data
* **TL;DR:** Addresses time-to-event outcomes (such as patient survival or customer churn) where the event has not yet occurred for some observations by the end of the study.
* **Key Concepts:**
  * **Censoring Mechanisms:** Distinguishing true event times $T$ from censoring times $C$ ($Y = \min(T, C)$, status $\delta = I(T \le C)$) and the assumption of independent censoring.
  * **Kaplan-Meier Survival Curve:** Non-parametric step-function estimator of the survival probability $S(t) = \Pr(T > t)$.
  * **Log-Rank Test:** Comparing survival curves across two or more groups.
  * **Cox Proportional Hazards Model:** Semi-parametric regression modeling the hazard rate $h(t|X) = h_0(t)\exp(\sum_{j=1}^p \beta_j X_j)$ without specifying the baseline hazard $h_0(t)$.

---

## Chapter 12: Unsupervised Learning
* **TL;DR:** Explores techniques for finding latent structure, low-dimensional representations, and natural groupings in unlabeled data.
* **Key Concepts:**
  * **Principal Component Analysis (PCA):** Finding orthogonal directions (loadings) that maximize sample variance; interpreting biplots and Proportion of Variance Explained (PVE).
  * **Matrix Completion:** Imputing missing entries in a data matrix via low-rank SVD approximations (used in recommender systems).
  * **$K$-Means Clustering:** Partitioning observations into $K$ clusters by iteratively assigning points to the nearest centroid and updating centroids to minimize within-cluster variation.
  * **Hierarchical Clustering:** Building a bottom-up dendrogram using Euclidean or correlation-based distances and linkage criteria (complete, average, single, centroid).

---

## Chapter 13: Multiple Testing
* **TL;DR:** Explains why testing hundreds or thousands of hypotheses simultaneously guarantees false positives unless $p$-values are adjusted to control family-wide or false discovery error rates.
* **Key Concepts:**
  * **Type I vs. Type II Errors & Power:** Balancing false positives ($\alpha$) against false negatives ($\beta$) when testing $m$ null hypotheses simultaneously.
  * **Family-Wise Error Rate (FWER):** Probability of making *at least one* false discovery ($\Pr(V \ge 1)$), controlled via Bonferroni ($\alpha / m$) or Holm's step-down method.
  * **False Discovery Rate (FDR):** Expected proportion of false positives among all rejected hypotheses ($\text{E}(V / R)$), controlled via the Benjamini-Hochberg procedure—the standard for high-dimensional genomics and A/B testing.
  * **Re-Sampling $p$-Values:** Estimating null distributions empirically via permutations when theoretical null assumptions fail.