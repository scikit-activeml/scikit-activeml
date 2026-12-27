"""
Module implementing the pool-based query strategy Active Learning by Feature
Mixing (ALFA-Mix).
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

from ..base import SingleAnnotatorPoolQueryStrategy, SkactivemlClassifier
from ..utils import (
    MISSING_LABEL,
    check_scalar,
    check_type,
    is_labeled,
    rand_argmax,
)
from ..utils._validation import _check_callable
from ._clustering import _set_random_state_if_supported
from ._target import _fit_and_resolve_estimator_target_spec


class AlfaMix(SingleAnnotatorPoolQueryStrategy):
    """Active Learning by Feature Mixing (ALFA-Mix)

    This class implements the closed-form solution of ALFA-Mix [1]_, which
    selects unlabeled samples whose predicted class changes when their
    representation is interpolated with the representations of labeled
    samples. For each class, the anchor `z_star` is the mean representation
    of the labeled samples of this class. An unlabeled sample with the
    representation `z_u` and the predicted class `y_star` is mixed with each
    anchor as `z_alpha = alpha * z_star + (1 - alpha) * z_u`, where `*` is
    the element-wise product. The interpolation `alpha` maximizes the
    first-order change of the cross-entropy loss `l(z) = -log p(y_star | z)`
    under the constraint

        `||alpha * (z_star - z_u)||
        <= epsilon / sqrt(n_features) * ||z_star - z_u||`,

    which gives

        `alpha = epsilon / sqrt(n_features) * ||z_star - z_u||
        * grad / ||grad|| / (z_star - z_u)`,

    where `grad` is the gradient of `l` at `z_u` and the division by
    `z_star - z_u` is element-wise. The sample becomes a candidate if the
    predicted class of `z_alpha` differs from `y_star` for at least one
    anchor. The bound `epsilon` grows in steps of `eps`, i.e.,
    `epsilon = eps, 2 * eps, ...`, until more than `batch_size` samples are
    candidates or `epsilon` reaches `max_eps`. The candidates are clustered
    into `batch_size` clusters based on their L2-normalized representations,
    and the candidate closest to each cluster center is selected. If there
    are fewer candidates than `batch_size`, the remaining samples are
    selected at random.

    The mixing happens in the input space of `clf`, i.e., `X` contains the
    representations on which `clf` predicts, such as the features of a
    pretrained backbone with `clf` as the classification head. The method
    `predict_proba` of `clf` should be differentiable with respect to `X`,
    otherwise few or no samples are candidates and the rest of the batch is
    selected at random.

    Parameters
    ----------
    eps : float > 0, default=0.2
        Step of the bound `epsilon` in the constraint
        `||alpha * (z_star - z_u)||
        <= epsilon / sqrt(n_features) * ||z_star - z_u||`.
        The default is the value of [1]_.
    max_eps : float >= eps, default=1.0
        Largest bound `epsilon`. The bound grows to the first multiple of
        `eps` that is at least `max_eps`, unless more than `batch_size`
        samples are candidates before. With `max_eps=eps`, only the bound
        `eps` is used. The default is the value of the original
        implementation.
    clf_grad_func : callable, default=None
        Function `clf_grad_func(clf, X, y_pred)` that returns the gradients
        of the cross-entropy loss `-log p(y_pred | x)` with respect to the
        samples `X` as an array of shape `(n_samples, n_features)`. Here,
        `y_pred` holds the column indices of the predicted classes in
        `clf.predict_proba(X)`. If `clf_grad_func=None`, the gradients are
        estimated by central finite differences, which cost `2 * n_features`
        calls of `clf.predict_proba`. For a `SkorchClassifier` whose module
        returns `(logits, embeddings)`, the gradients can be computed by::

            import torch
            import torch.nn.functional as F

            def clf_grad_func(clf, X, y_pred):
                module = clf.neural_net_.module_.eval()
                device = clf.neural_net_.device
                X = torch.tensor(
                    X, dtype=torch.float32, device=device, requires_grad=True
                )
                logits = module(X)[0]
                y_pred = torch.as_tensor(y_pred, device=device)
                loss = F.cross_entropy(logits, y_pred, reduction="sum")
                return torch.autograd.grad(loss, X)[0].cpu().numpy()

        For a module that returns only the logits, drop the `[0]`. This
        function passes all samples through the module at once, so large
        pools may need to be split into chunks.
    cluster_algo : ClusterMixin.__class__, default=KMeans
        The cluster algorithm to be used. It must implement a `fit_transform`
        method, which takes samples `X` as inputs and returns their distances
        to the cluster centers, e.g., `sklearn.cluster.KMeans` and
        `sklearn.cluster.MiniBatchKMeans`.
    cluster_algo_dict : dict, default=None
        The parameters passed to the clustering algorithm `cluster_algo`,
        excluding the parameter for the number of clusters.
    n_cluster_param_name : string, default="n_clusters"
        The name of the parameter for the number of clusters.
    missing_label : scalar or string or np.nan or None, default=np.nan
        Value to represent a missing label.
    random_state : None or int or np.random.RandomState, default=None
        The random state to use.

    References
    ----------
    .. [1] A. Parvaneh, E. Abbasnejad, D. Teney, R. Haffari, A. van den
       Hengel, and J. Q. Shi. Active Learning by Feature Mixing. In IEEE/CVF
       Conf. Comput. Vis. Pattern Recognit., 2022.
    """

    def __init__(
        self,
        eps=0.2,
        max_eps=1.0,
        clf_grad_func=None,
        cluster_algo=KMeans,
        cluster_algo_dict=None,
        n_cluster_param_name="n_clusters",
        missing_label=MISSING_LABEL,
        random_state=None,
    ):
        self.eps = eps
        self.max_eps = max_eps
        self.clf_grad_func = clf_grad_func
        self.cluster_algo = cluster_algo
        self.cluster_algo_dict = cluster_algo_dict
        self.n_cluster_param_name = n_cluster_param_name
        super().__init__(
            missing_label=missing_label,
            random_state=random_state,
        )

    def query(
        self,
        X,
        y,
        clf,
        fit_clf=True,
        sample_weight=None,
        candidates=None,
        batch_size=1,
        return_utilities=False,
    ):
        """Determines for which candidate samples labels are to be queried.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data set, usually complete, i.e., including the labeled
            and unlabeled samples.
        y : array-like of shape (n_samples,)
            Labels of the training data set (possibly including unlabeled ones
            indicated by `self.missing_label`).
        clf : skactiveml.base.SkactivemlClassifier
            Classifier implementing the methods `fit` and `predict_proba`.
        fit_clf : bool, default=True
            Defines whether the classifier `clf` should be fitted on `X`, `y`,
            and `sample_weight`.
        sample_weight : array-like of shape (n_samples,), default=None
            Weights of training samples in `X`.
        candidates : None or array-like of shape (n_candidates,), dtype=int or\
                array-like of shape (n_candidates, n_features), default=None
            - If `candidates` is `None`, the unlabeled samples from
              `(X,y)` are considered as `candidates`.
            - If `candidates` is of shape `(n_candidates,)` and of type
              `int`, `candidates` is considered as the indices of the
              samples in `(X,y)`.
            - If `candidates` is of shape `(n_candidates, ...)`, the
              candidate samples are directly given in `candidates` (not
              necessarily contained in `X`).

            The anchors are computed from the labeled samples in `X`.
        batch_size : int, default=1
            The number of samples to be selected in one AL cycle. If it
            exceeds the number of candidates, it is reduced to that number and
            a warning is raised.
        return_utilities : bool, default=False
            If `True`, also return the utilities based on the query strategy.

        Returns
        -------
        query_indices : numpy.ndarray of shape (batch_size,)
            The query indices indicate for which candidate sample a label is
            to be queried, e.g., `query_indices[0]` indicates the first
            selected sample. A sample is selected at most once per batch.

            - If `candidates` is `None` or of shape
              `(n_candidates,)`, the indexing refers to the samples in
              `X`.
            - If `candidates` is of shape `(n_candidates, n_features)`,
              the indexing refers to the samples in `candidates`.
        utilities : numpy.ndarray of shape (batch_size, n_samples) or \
                numpy.ndarray of shape (batch_size, n_candidates)
            The utilities of samples after each selected sample of the batch,
            e.g., `utilities[0]` indicates the utilities used for selecting
            the first sample (with index `query_indices[0]`) of the batch.
            The row of a cluster holds the negative distances of the
            candidates in this cluster to its center, and `-np.inf` for the
            other samples. The rows of the random selection, if there are
            fewer candidates than `batch_size`, hold zeros. Utilities for
            samples that are not passed as `candidates` and for samples that
            have already been selected will be set to np.nan.

            - If `candidates` is `None` or of shape
              `(n_candidates,)`, the indexing refers to the samples in
              `X`.
            - If `candidates` is of shape `(n_candidates, n_features)`,
              the indexing refers to the samples in `candidates`.
        """
        clf, target_spec = _fit_and_resolve_estimator_target_spec(
            self,
            clf,
            X,
            y,
            fit_estimator=fit_clf,
            sample_weight=sample_weight,
            estimator_name="clf",
            fit_name="fit_clf",
            estimator_types=(SkactivemlClassifier,),
        )

        # Validate input parameters.
        X, y, candidates, batch_size, return_utilities = self._validate_data(
            X,
            y,
            candidates,
            batch_size,
            return_utilities,
            reset=True,
            target_type=target_spec.target_type,
        )
        X_cand, mapping = self._transform_candidates(
            candidates, X, y, target_type=target_spec.target_type
        )
        check_scalar(
            self.eps, "eps", (int, float), min_val=0, min_inclusive=False
        )
        check_scalar(self.max_eps, "max_eps", (int, float), min_val=self.eps)
        if self.clf_grad_func is None:
            grad_func = _loss_gradients
        else:
            _check_callable(
                self.clf_grad_func, "clf_grad_func", n_positional_parameters=3
            )
            grad_func = self.clf_grad_func
        check_type(
            self.cluster_algo_dict, "cluster_algo_dict", (dict, type(None))
        )
        cluster_algo_dict = (
            {}
            if self.cluster_algo_dict is None
            else self.cluster_algo_dict.copy()
        )
        check_type(self.n_cluster_param_name, "n_cluster_param_name", str)

        # Anchors, i.e., the mean representations of the labeled samples per
        # class. A class without labeled samples uses the mean of all labeled
        # samples, which is added only once.
        is_lbld = is_labeled(y, missing_label=self.missing_label_)
        X_lbld, y_lbld = X[is_lbld], y[is_lbld]
        anchors = []
        if len(X_lbld) > 0:
            for c in target_spec.classes:
                is_class = y_lbld == c
                if is_class.any():
                    anchors.append(X_lbld[is_class].mean(axis=0))
            if len(anchors) < len(target_spec.classes):
                anchors.append(X_lbld.mean(axis=0))

        # Candidates whose predicted class changes for at least one anchor
        # with one of the bounds `eps, 2 * eps, ...`.
        n_bounds = int(np.ceil(np.round(self.max_eps / self.eps, 9)))
        bounds = self.eps * np.arange(1, n_bounds + 1)
        first_bound = _first_changing_bound(
            clf, X_cand, anchors, bounds, batch_size, grad_func
        )
        mix_cand = np.flatnonzero(first_bound >= 0)

        # Cluster the candidates and select the candidate closest to each
        # cluster center. The remaining samples are selected at random.
        n_clusters = min(batch_size, len(mix_cand))
        utilities_cand = np.zeros((batch_size, len(X_cand)))
        if n_clusters > 0:
            cluster_algo_dict[self.n_cluster_param_name] = n_clusters
            _set_random_state_if_supported(
                self.cluster_algo, cluster_algo_dict, self.random_state
            )
            cluster_obj = self.cluster_algo(**cluster_algo_dict)
            dist = cluster_obj.fit_transform(normalize(X_cand[mix_cand]))
            labels = dist.argmin(axis=1)
            utilities_cand[:n_clusters] = -np.inf
            for b in range(n_clusters):
                in_cluster = labels == b
                utilities_cand[b, mix_cand[in_cluster]] = -dist[in_cluster, b]

        if mapping is not None:
            utilities = np.full((batch_size, len(X)), np.nan)
            utilities[:, mapping] = utilities_cand
        else:
            utilities = utilities_cand
        query_indices = []
        for b in range(batch_size):
            utilities[b, query_indices] = np.nan
            idx = rand_argmax(utilities[b], random_state=self.random_state_)
            query_indices.append(int(idx[0]))
        query_indices = np.asarray(query_indices, dtype=int)

        if return_utilities:
            return query_indices, utilities
        else:
            return query_indices


def _first_changing_bound(clf, X_cand, anchors, bounds, batch_size, grad_func):
    """Returns for each candidate the index of the first bound in `bounds` for
    which the predicted class of a mixture with an anchor changes, or `-1`.
    The bounds are tried in order until more than `batch_size` candidates
    have changed. The mixtures are computed in double precision, but `clf` and
    `grad_func` receive samples in the precision of `X_cand`."""
    first_bound = np.full(len(X_cand), -1)
    if len(anchors) == 0:
        return first_bound
    probas = _predict_proba(clf, X_cand)
    y_star = probas.argmax(axis=1)
    grads = np.asarray(grad_func(clf, X_cand, y_star), dtype=np.float64)
    if grads.shape != X_cand.shape:
        raise ValueError(
            f"`clf_grad_func` must return an array of shape {X_cand.shape}, "
            f"but returned an array of shape {grads.shape}."
        )
    dtype = X_cand.dtype if X_cand.dtype.kind == "f" else np.float64
    X_cand = np.asarray(X_cand, dtype=np.float64)
    grad_norms = np.linalg.norm(grads, axis=1)
    has_grad = grad_norms > 0
    grad_dirs = np.zeros_like(grads)
    grad_dirs[has_grad] = grads[has_grad] / grad_norms[has_grad, None]
    for i, bound in enumerate(bounds):
        eps = bound / np.sqrt(X_cand.shape[1])
        for anchor in anchors:
            diffs = anchor - X_cand
            diff_norms = np.linalg.norm(diffs, axis=1, keepdims=True)
            alpha = eps * diff_norms * grad_dirs / (diffs + 1e-8)
            X_mix = (1 - alpha) * X_cand + alpha * anchor
            y_mix = _predict_proba(clf, X_mix.astype(dtype)).argmax(axis=1)
            first_bound[(y_mix != y_star) & (first_bound < 0)] = i
        if np.sum(first_bound >= 0) > batch_size:
            break
    return first_bound


def _predict_proba(clf, X):
    """Predicts the probabilities, ignoring further outputs of `clf`."""
    probas = clf.predict_proba(X)
    if isinstance(probas, tuple):
        probas = probas[0]
    return np.asarray(probas, dtype=np.float64)


def _loss_gradients(clf, X, y_star):
    """Estimates the gradients of `-log p(y_star | x)` with respect to `x` by
    central finite differences.

    The step size depends on the lower precision of `X` and
    `clf.sample_dtype`, if available. The precision of `X` is kept to not
    change the inputs of `clf`. The differences are divided by the steps that
    are actually represented in this precision.
    """
    n_samples, n_features = X.shape
    rows = np.arange(n_samples)
    tiny = np.finfo(np.float64).tiny
    dtype = X.dtype if np.issubdtype(X.dtype, np.floating) else np.float64
    X = np.asarray(X, dtype=dtype)
    eps = np.finfo(dtype).eps
    sample_dtype = getattr(clf, "sample_dtype", None)
    if sample_dtype is not None and np.issubdtype(sample_dtype, np.floating):
        eps = max(eps, np.finfo(sample_dtype).eps)
    step_scale = np.cbrt(eps)
    grads = np.empty((n_samples, n_features))
    for j in range(n_features):
        step = (step_scale * np.maximum(1.0, np.abs(X[:, j]))).astype(dtype)
        X_plus, X_minus = X.copy(), X.copy()
        X_plus[:, j] += step
        X_minus[:, j] -= step
        diff = X_plus[:, j].astype(np.float64) - X_minus[:, j]
        p_plus = _predict_proba(clf, X_plus)[rows, y_star]
        p_minus = _predict_proba(clf, X_minus)[rows, y_star]
        grads[:, j] = (
            np.log(np.maximum(p_minus, tiny))
            - np.log(np.maximum(p_plus, tiny))
        ) / diff
    return grads
