# Fundamentals of Machine Learning – L3

## Principal Component Analysis and K-Means Clustering

**Assigned in:** L3
**Due in:** L4

---

Use the cleaned [Ames](https://en.wikipedia.org/wiki/Ames,_Iowa) ([map](https://maps.app.goo.gl/mFHHJwsmGaAr7iQm9)) Housing Dataset, with appropriate encoding for the categorical features, and scale the dataset using min-max scaling. See also [here](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) and [here](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_samples.html).

### Task 1

Use PCA to reduce the dataset to 98% of the variance. How much of the dataset's variance does each principal component explain (see `explained_variance_ratio_`)? How many features are you left with? How many principal components are needed if you want to retain 95%, 90%, and 80% of the variance, respectively? Plot the cumulative variance as a function of the number of principal components.

### Task 2

Using the dataset reduced to each of the four variance thresholds mentioned above, train one k-means clustering model each. Use the elbow method to find the optimal number of clusters. Draw the plot. Draw silhouette plots for several numbers of clusters. Also create a scatter plot in which the first 2 principal components are shown as points. Color the points differently according to their cluster. Also represent the respective centroids with a different symbol. Are there differences? Explain.

For scaling the data, use both min-max scaling and normalization. Does taking the logarithm of features (where it makes sense) make a difference? How do the results differ? Try to find an explanation.

### Task 3

Try to see the influence of the features on the most important principal components. Use the following for this:

```python
loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
```

Represent this graphically.

### Task 4

Explain in your own words what characteristics each cluster has, e.g. "in cluster X you tend to find houses with characteristics a, b, and c." Use, for example, visualizations from Task 1.

### Task 5

Give the model some data points it has never seen before. Invent a few plausible houses yourself. Which cluster are they assigned to? Is this, intuitively, right or wrong? Explain.

> **Hint:** before inference, the data point must be transformed using the PCA — why?

---

## Bonus

**a.** Draw interactive 3D scatter plots (zoom and rotate) using the first 3 principal components, colored differently, for each clustering. Also draw the respective centroids with a different symbol. What additional patterns can you read? How do you interpret the results? Is k-means suitable for this data, or should a different clustering method be used? Why?

**b.** Create a second, identical plot. This time, color the points according to the six price categories defined in the previous lab assignment, e.g. the most expensive class in blue, the second most expensive in green, and so on. What do you notice? Compare the classification by price categories with the optimal clusters you have now found. Explain.

> **Hint:** also think about feature importance and the composition of the principal components.
