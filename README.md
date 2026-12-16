# Mubara Saleem — Professional Portfolio + Interactive ML Lab

A responsive personal portfolio with an embedded, browser-based machine learning learning lab. The original portfolio sections, content, and visual identity are retained; the new lab is added as an additional section.

## Included algorithms

1. **Linear Regression** — least-squares slope/intercept, scatter plot, fitted line and R².
2. **Logistic Regression** — sigmoid model, probability estimates, decision boundary and held-out accuracy.
3. **K-Nearest Neighbors** — adjustable K, nearest-neighbor highlighting and held-out accuracy.
4. **K-Means** — adjustable cluster count, iterative centroid updates, cluster plot and within-cluster sum of squares.
5. **Decision Tree** — Gini-based splits, adjustable maximum depth, learned rule display and held-out accuracy.
6. **Random Forest** — bootstrap-sampled decision trees, majority voting, adjustable tree count/depth and held-out accuracy.
7. **Linear SVM** — hinge-loss style linear classifier, support-margin visualization and held-out accuracy.
8. **Gaussian Naive Bayes** — class-wise feature distributions, posterior probabilities and held-out accuracy.

The lab includes generated sample data, CSV upload, adjustable parameters, run/reset/regenerate controls, metrics, simple explanations, and a side-by-side classification benchmark. Models are implemented in JavaScript in the browser; the results are computed from the active dataset rather than hardcoded examples.

## Files

- `index.html` — portfolio and interactive lab structure
- `styles.css` — original portfolio styles plus responsive lab styles
- `script.js` — mobile navigation and ML implementations
- `README.md` — setup and deployment notes

## Run locally

Open `index.html` in a modern browser. The chart visualization library (Chart.js 4.4.7) and web fonts are loaded from public CDNs, so an internet connection is needed for those assets. The algorithm calculations run locally in the browser and do not need a backend, account, or paid API.

## CSV format

Upload a CSV with a header row and at least two numeric columns. The first two numeric columns are used as the plotted features. If a third numeric column is available, it is used as the class label; otherwise the lab derives a two-class label from the median of the second feature. For best classification results, use a two-class dataset with a numeric label column. Linear Regression uses the first two numeric columns as X and Y.

## Deploy on GitHub Pages

1. Extract the ZIP archive.
2. Upload `index.html`, `styles.css`, `script.js`, and `README.md` to the root of a GitHub repository.
3. In the repository, open **Settings → Pages**.
4. Under **Build and deployment**, choose **Deploy from a branch**.
5. Select branch `main` and folder `/ (root)`, then save.
6. Wait for GitHub Pages to publish the site.

No build step or backend is required. Keep the three site files in the same repository directory because the HTML links to `styles.css` and `script.js` by relative path.

## Notes on the educational implementations

These are lightweight, transparent implementations intended for learning and experimentation, not production model training. Logistic Regression and the linear SVM create linear decision boundaries; the decision tree uses axis-aligned Gini splits; Gaussian Naive Bayes assumes normally distributed features within each class. Classification metrics use a randomized 75/25 train/test split. Small datasets can produce variable scores between runs.
