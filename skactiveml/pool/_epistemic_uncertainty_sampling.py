"""
Implementation of epistemic uncertainty sampling.
"""

# Author: Pascal Mergard <Pascal.Mergard@student.uni-kassel.de>
#         Marek Herde <marek.herde@uni-kassel.de>
import warnings
from numbers import Real

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import minimize_scalar, minimize, LinearConstraint
from scipy.special import xlogy, xlog1py
from sklearn.linear_model import LogisticRegression
from sklearn.utils.extmath import safe_sparse_dot

from ..base import SingleAnnotatorPoolQueryStrategy, SkactivemlClassifier
from ..classifier import SklearnClassifier, ParzenWindowClassifier
from ..utils import (
    is_labeled,
    simple_batch,
    check_scalar,
    MISSING_LABEL,
)
from ._target import _fit_and_resolve_estimator_target_spec


class EpistemicUncertaintySampling(SingleAnnotatorPoolQueryStrategy):
    """Epistemic Uncertainty Sampling (EpisUS)

    This class implements the Epistemic Uncertainty Sampling (EpisUS) query
    strategy [1]_, which distinguishes epistemic from aleatoric uncertainty and
    queries samples with maximal epistemic uncertainty, meaning predictions
    vary most across models that are well-supported by the current data. It
    implements this via relative-likelihood based degrees of support and
    provides instantiations for Parzen windows, decision trees, and logistic
    regression. The current implementation only supports binary
    classification tasks and the following classifiers:

    - `skactiveml.classifier.ParzenWindowClassifier` and
    - `sklearn.linear_model.LogisticRegression`.

    Parameters
    ----------
    precompute : boolean, default=False
        Whether to approximate the scores for a `ParzenWindowClassifier` with
        a table. The table holds the exact scores for integer kernel frequency
        estimates, is interpolated between them, and is reused by later
        queries. Has no effect for other classifiers.
    missing_label : scalar or string or np.nan or None, default=np.nan
        Value to represent a missing label.
    random_state : int or np.random.RandomState, default=None
        The random state to use.

    References
    ----------
    .. [1] V.-L. Nguyen, S. Destercke, and E. Hüllermeier. Epistemic
       Uncertainty Sampling. In Int. Conf. Discov. Sci., pages 72–86, 2019.
    """

    def __init__(
        self,
        precompute=False,
        missing_label=MISSING_LABEL,
        random_state=None,
    ):
        super().__init__(
            missing_label=missing_label,
            random_state=random_state,
        )
        self.precompute = precompute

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
        clf : skactiveml.classifier.ParzenWindowClassifier or \
                wrapped sklearn.linear_model.LogisticRegression
            Only the Parzen Window Classifier and a wrapped sklearn
            logistic regression are supported as classifiers.
        fit_clf : bool, default=True
            Defines whether the classifier should be fitted on `X`, `y`, and
            `sample_weight`.
        sample_weight : array-like of shape (n_samples,), default=None
            Weights of training samples in `X`.
        candidates : None or array-like of shape (n_candidates), dtype=int or \
                array-like of shape (n_candidates, n_features), default=None
            - If `candidates` is `None`, the unlabeled samples from
              `(X,y)` are considered as `candidates`.
            - If `candidates` is of shape `(n_candidates,)` and of type
              `int`, `candidates` is considered as the indices of the
              samples in `(X,y)`.
            - If `candidates` is of shape `(n_candidates, ...)`, the
              candidate samples are directly given in `candidates` (not
              necessarily contained in `X`).
        batch_size : int, default=1
            The number of samples to be selected in one AL cycle.
        return_utilities : bool, default=False
            If `True`, also return the utilities based on the query strategy.

        Returns
        -------
        query_indices : numpy.ndarray of shape (batch_size,)
            The query indices indicate for which candidate sample a label is
            to be queried, e.g., `query_indices[0]` indicates the first
            selected sample.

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
            Utilities for labeled samples will be set to np.nan.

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

        X_cand, mapping = self._transform_candidates(candidates, X, y)

        # Chose the correct method for the given classifier.
        if isinstance(clf, ParzenWindowClassifier):
            # Create precompute_array if necessary.
            if not isinstance(self.precompute, bool):
                raise TypeError(
                    "'precompute' should be of type bool but {} "
                    "were given".format(type(self.precompute))
                )
            freq = clf.predict_freq(X_cand)
            if self.precompute:
                if getattr(self, "_precompute_array", None) is None:
                    self._precompute_array = np.full((2, 2), np.nan)
                    self._interpolation_cache = {}
                # Reproduce the rectangle a fresh query would allocate.
                # Delaunay diagonals can change with the surrounding grid,
                # so interpolating the entire retained table changes scores.
                interpolation_shape = tuple(
                    2 if maximum <= 1 else int(maximum) + 2
                    for maximum in np.max(freq, axis=0)
                )
                (
                    utilities_cand,
                    self._precompute_array,
                ) = _epistemic_uncertainty_pwc(
                    freq,
                    self._precompute_array,
                    self._interpolation_cache,
                    interpolation_shape,
                )
            else:
                utilities_cand, _ = _epistemic_uncertainty_pwc(freq)
        elif isinstance(clf, SklearnClassifier) and isinstance(
            clf.estimator_, LogisticRegression
        ):
            mask_labeled = is_labeled(y, self.missing_label_)
            if sample_weight is None:
                sample_weight_masked = None
            else:
                sample_weight = np.asarray(sample_weight)
                sample_weight_masked = sample_weight[mask_labeled]
            utilities_cand = _epistemic_uncertainty_logreg(
                X_cand=X_cand,
                X=X[mask_labeled],
                y=y[mask_labeled],
                clf=clf,
                sample_weight=sample_weight_masked,
            )
        else:
            raise TypeError(
                f"`clf` must be of type `ParzenWindowClassifier` or "
                f"a wrapped `LogisticRegression` classifier. "
                f"The given is of type {type(clf)}."
            )

        if mapping is None:
            utilities = utilities_cand
        else:
            utilities = np.full(len(X), np.nan)
            utilities[mapping] = utilities_cand

        return simple_batch(
            utilities,
            self.random_state_,
            batch_size=batch_size,
            return_utilities=return_utilities,
        )


def _epistemic_uncertainty_pwc(
    freq,
    precompute_array=None,
    interpolation_cache=None,
    interpolation_shape=None,
):
    """Computes the epistemic uncertainty score for a Parzen Window Classifier
    (PWC) [1]_.

    Only applicable to two class problems.

    Parameters
    ----------
    freq : np.ndarray of shape (n_samples, 2)
        The class frequency estimates.
    precompute_array : np.ndarray of a quadratic shape, default=None
        Used to interpolate and speed up the calculation. Will be enlarged if
        necessary. All entries that are 'np.nan' will be filled.
    interpolation_cache : dict or None, default=None
        Interpolation state retained across queries by the strategy. Reused
        while the table shape is unchanged. Existing values must not change.
    interpolation_shape : tuple of int or None, default=None
        Shape of the active grid rectangle. If `None`, use the entire table.
        The remaining precomputed values are retained for subsequent queries.

    Returns
    -------
    utilities : np.ndarray of shape (n_samples,)
        The calculated epistemic uncertainty scores.
    precompute_array : np.nparray of quadratic shape with length
            int(np.max(freq) + 1)
        The enlarged `precompute_array`. Will be None if the given is None.

    References
    ---------
    .. [1] V.-L. Nguyen, S. Destercke, and E. Hüllermeier. Epistemic
       Uncertainty Sampling. In Int. Conf. Discov. Sci., pages 72–86, 2019.
    """
    if freq.shape[1] != 2:
        raise ValueError(
            "Epistemic is only implemented for two-class "
            "problems, {} classes were given."
            "".format(freq.shape[1])
        )
    utilities = np.full((len(freq)), np.nan)
    if precompute_array is not None:
        new_shape = [
            int(maximum) + 2 if size < maximum + 1 else size
            for size, maximum in zip(precompute_array.shape, np.max(freq, 0))
        ]
        if interpolation_shape is not None:
            new_shape = np.maximum(new_shape, interpolation_shape)
        padding = [
            (0, new - old)
            for old, new in zip(precompute_array.shape, new_shape)
        ]
        if any(after for _, after in padding):
            precompute_array = np.pad(
                precompute_array, padding, constant_values=np.nan
            )

        # precompute the epistemic uncertainty:
        for N, P in np.argwhere(np.isnan(precompute_array)):
            pi1 = -minimize_scalar(
                _pwc_ml_1,
                method="Bounded",
                bounds=(0.0, 1.0),
                args=(N, P),
            ).fun

            pi0 = -minimize_scalar(
                _pwc_ml_0,
                method="Bounded",
                bounds=(0.0, 1.0),
                args=(N, P),
            ).fun

            pi = np.array([pi0, pi1])
            precompute_array[N, P] = np.min(pi, axis=0)
        interpolation_table = precompute_array
        if interpolation_shape is not None:
            n_rows, n_columns = interpolation_shape
            interpolation_table = precompute_array[:n_rows, :n_columns]
        utilities = _interpolate(
            interpolation_table, freq, interpolation_cache
        )
    else:
        for i, f in enumerate(freq):
            pi1 = -minimize_scalar(
                _pwc_ml_1,
                method="Bounded",
                bounds=(0.0, 1.0),
                args=(f[0], f[1]),
            ).fun

            pi0 = -minimize_scalar(
                _pwc_ml_0,
                method="Bounded",
                bounds=(0.0, 1.0),
                args=(f[0], f[1]),
            ).fun

            pi = np.array([pi0, pi1])
            utilities[i] = np.min(pi, axis=0)
    return utilities, precompute_array


def _interpolate(precompute_array, freq, cache=None):
    """Linear interpolation.

    For further information, see `scipy.interpolate.griddata`.

    Parameters
    ----------
    precompute_array : np.ndarray of a quadratic shape
        Data values. The length should be greater than int(np.max(freq) + 1).
    freq : np.ndarray of shape (n_samples, 2)
        Points at which to interpolate data.
    cache : dict or None, default=None
        Interpolator storage for a table whose existing values do not change.

    Returns
    -------
        Array of interpolated values.
    """
    cache = {} if cache is None else cache
    if cache.get("shape") != precompute_array.shape:
        points = np.indices(precompute_array.shape).reshape(2, -1).T
        cache["interpolator"] = LinearNDInterpolator(
            points, precompute_array.ravel()
        )
        cache["shape"] = precompute_array.shape
    return cache["interpolator"](freq)


def _pwc_ml_1(theta, n, p):
    """Calculates the maximum likelihood for class 1 of epistemic for Parzen
    Window Classifier (PWC).

    Parameters
    ----------
    theta : array-like
        The parameter vector.
    n : float
        Frequency estimate for the negative class.
    p : float
        Frequency estimate for the positive class.

    Returns
    -------
        float
        The maximum likelihood for class 1 of epistemic for PWC.
    """
    if (n == 0.0) and (p == 0.0):
        return -1.0
    log_likelihood = xlogy(p, theta) + xlog1py(n, -theta)
    log_maximum = xlogy(p, p / (n + p)) + xlogy(n, n / (n + p))
    piH = np.exp(log_likelihood - log_maximum)
    return -np.minimum(piH, 2 * theta - 1)


def _pwc_ml_0(theta, n, p):
    """
    Calculates the maximum likelihood for class 0 of epistemic for Parzen
    Window Classifier (PWC).

    Parameters
    ----------
    theta : array-like
        The parameter vector.
    n : float
        Frequency estimate for the negative class.
    p : float
        Frequency estimate for the positive class.

    Returns
    -------
        float
        The maximum likelihood for class 0 of epistemic for PWC.
    """
    if (n == 0.0) and (p == 0.0):
        return -1.0
    log_likelihood = xlogy(p, theta) + xlog1py(n, -theta)
    log_maximum = xlogy(p, p / (n + p)) + xlogy(n, n / (n + p))
    piH = np.exp(log_likelihood - log_maximum)
    return -np.minimum(piH, 1 - 2 * theta)


# Epistemic uncertainty scores for logistic regression.
def _epistemic_uncertainty_logreg(X_cand, X, y, clf, sample_weight=None):
    """Calculates the epistemic uncertainty score for logistic regression [1]_.

    Only applicable to two class problems.

    Parameters
    ----------
    X_cand : np.ndarray
        The unlabeled pool from which to choose.
    X : np.ndarray
        The labeled pool used to fit the classifier.
    y : np.array
        The labels of the labeled pool X.
    clf : skactiveml.classifier.SklearnClassifier
        A fitted wrapper around logistic regression.
    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights for `X`, only used if `clf` is a logistic regression
        classifier.

    Returns
    -------
    utilities : np.ndarray of shape (n_samples_cand,)
        The calculated epistemic uncertainty scores.

    References
    ---------
    .. [1] V.-L. Nguyen, S. Destercke, and E. Hüllermeier. Epistemic
       Uncertainty Sampling. In Int. Conf. Discov. Sci., pages 72–86, 2019.
    """
    if not isinstance(clf, SklearnClassifier) or not isinstance(
        clf.estimator, LogisticRegression
    ):
        raise TypeError(
            "clf has to be a wrapped LogisticRegression "
            "classifier but \n{}\n was given.".format(clf)
        )
    if len(clf.classes_) != 2:
        raise ValueError(
            "epistemic is only implemented for two-class "
            "problems, {} classes were given."
            "".format(len(clf.classes_))
        )

    y = np.where(np.asarray(y) == clf.classes_[1], 1, -1)

    # Get the probability predictions.
    probas = clf.predict_proba(X_cand)

    # Get the regularization parameter from the clf. Since scikit-learn
    # 1.10, `alpha = 1 / C` replaces the deprecated `C`.
    C = getattr(clf, "C", None)
    gamma = 1 / C if isinstance(C, Real) else clf.alpha

    # Get weights from the classifier.
    if clf.is_fitted_:
        w_ml = np.append(clf.coef_, clf.intercept_).flatten()
    else:
        warnings.warn(
            "The given classifier is not fitted or was fitted with "
            "zero labels. Epistemic uncertainty sampling will fall "
            "back to random sampling."
        )
        w_ml = np.zeros(X.shape[1] + 1)

    # Keep the reference loss to normalize likelihoods without underflow.
    loss_ml = _loglike_logreg(
        w=w_ml, X=X, y=y, gamma=gamma, sample_weight=sample_weight
    )

    # Set the initial guess for minimize function.
    x0 = np.zeros((X_cand.shape[1] + 1))

    # Set initial epistemic scores.
    pi1 = np.maximum(2 * probas[:, 1] - 1, 0)
    pi0 = np.maximum(1 - 2 * probas[:, 1], 0)

    # Compute pi0, pi1 for every x in candidates.
    for i, x in enumerate(X_cand):
        Qn = np.linspace(0.01, 0.5, num=50, endpoint=True)
        Qp = np.linspace(0.5, 1.0, num=50, endpoint=False)

        A = np.append(x, 1)  # Used for the LinearConstraint
        for q in range(50):
            alpha_n, alpha_p = Qn[0], Qp[-1]
            if 2 * alpha_p - 1 > pi1[i]:
                # Compute theta for alpha_p and x.
                theta_p = _theta(
                    func=_loglike_logreg,
                    alpha=alpha_p,
                    x0=x0,
                    A=A,
                    args=(X, y, sample_weight, gamma),
                )
                # Compute the  degrees of support for theta_p.
                pi1[i] = np.maximum(
                    pi1[i],
                    np.minimum(
                        _pi_h(
                            theta=theta_p,
                            loss_ml=loss_ml,
                            X=X,
                            y=y,
                            sample_weight=sample_weight,
                            gamma=gamma,
                        ),
                        2 * alpha_p - 1,
                    ),
                )
            if 1 - 2 * alpha_n > pi0[i]:
                # Compute theta for alpha_n and x.
                theta_n = _theta(
                    func=_loglike_logreg,
                    alpha=alpha_n,
                    x0=x0,
                    A=A,
                    args=(X, y, sample_weight, gamma),
                )
                # Compute the  degrees of support for theta_n.
                pi0[i] = np.maximum(
                    pi0[i],
                    np.minimum(
                        _pi_h(
                            theta=theta_n,
                            loss_ml=loss_ml,
                            X=X,
                            y=y,
                            sample_weight=sample_weight,
                            gamma=gamma,
                        ),
                        1 - 2 * alpha_n,
                    ),
                )
            Qn, Qp = np.delete(Qn, 0), np.delete(Qp, -1)

    return np.min(np.array([pi0, pi1]), axis=0)


def _pi_h(theta, loss_ml, X, y, sample_weight=None, gamma=1):
    """Computes the normalized likelihood from a difference of losses [1]_.

    Parameters
    ----------
    theta : np.ndarray of shape (n_features + 1,)
        Coefficient vector.
    loss_ml : float
        The logistic loss of the fitted model on the training data, computed
        with `_loglike_logreg` using the same sample weights and
        regularization.
    X : np.ndarray
        The labeled pool used to fit the classifier.
    y : np.ndarray
        Labels of the labeled pool `X`, encoded as -1 and +1.
    sample_weight : np.ndarray of shape (n_samples,), default=None
        Sample weights for X, only used if clf is a logistic regression
        classifier.
    gamma : float
        The regularization parameter.

    Returns
    -------
    pi_h : float
        The normalized likelihood.

    References
    ---------
    .. [1] V.-L. Nguyen, S. Destercke, and E. H¨ullermeier. Epistemic
       Uncertainty Sampling. In Int. Conf. Discov. Sci., pages 72–86, 2019.
    """
    check_scalar(loss_ml, name="loss_ml", target_type=(float, int))

    loss_theta = _loglike_logreg(
        w=theta, X=X, y=y, sample_weight=sample_weight, gamma=gamma
    )
    return np.exp(loss_ml - loss_theta)


def _loglike_logreg(w, X, y, sample_weight=None, gamma=1):
    """Computes the logistic loss.

    Parameters
    ----------
    w : np.ndarray of shape (n_features + 1,)
        Coefficient vector.
    X : array-like of shape (n_samples, n_features)
        Training data.
    y : np.ndarray of shape (n_samples,)
        Training labels encoded as -1 and +1.
    sample_weight : array-like of shape (n_samples,) default=None
        Array of weights that are assigned to individual samples.
        If not provided, then each sample is given unit weight.
    gamma : float
        Regularization parameter. gamma is equal to 1 / C.

    Returns
    -------
    out : float
        Logistic loss, the negative of the log of the logistic function.
    """
    if len(y) == 0:
        return np.log(2) * len(X)
    return _logistic_loss(
        w=w, X=X, y=y, alpha=gamma, sample_weight=sample_weight
    )


def _theta(func, alpha, x0, A, args=()):
    """Calculates the parameter vector as it is shown in Eq. (22) in [1]_.

     Parameters
     ----------
     func : callable
         The function to be optimized.
     alpha : float
         ln(alpha/(1-alpha)) will used as bound for the constraint.
     x0 : np.ndarray of shape (n,)
         Initial guess. Array of real elements of size (n,), where `n` is the
         number of independent variables.
     A : np.ndarray
         Matrix defining the constraint.
     args : tuple
         Will be pass to func.

     Returns
     -------
     x : np.ndarray
         The optimized parameter vector.

     References
     ---------
    .. [1] V.-L. Nguyen, S. Destercke, and E. H¨ullermeier. Epistemic
        Uncertainty Sampling. In Int. Conf. Discov. Sci., pages 72–86, 2019.
    """
    bounds = np.log(alpha / (1 - alpha))
    constraints = LinearConstraint(A=A, lb=bounds, ub=bounds)
    res = minimize(
        func, x0=x0, method="SLSQP", constraints=constraints, args=args
    )
    return res.x


def _logistic_loss(w, X, y, alpha, sample_weight=None):
    """Computes the logistic loss.

    This function is a modification from scikit-learn [1]_:

    https://github.com/scikit-learn/scikit-learn/blob/1.0.X/sklearn/linear_model/_logistic.py

    distributed under the BSD 3-Clause License.

    Copyright (c) 2007-2021 The scikit-learn developers.

    All rights reserved.

    The full license text is distributed with scikit-activeml in
    `LICENSES/scikit-learn/COPYING-1.0.X`.

    Parameters
    ----------
    w : ndarray of shape (n_features,) or (n_features + 1,)
        Coefficient vector.
    X : array-like of shape (n_samples, n_features)
        Training data.
    y : ndarray of shape (n_samples,)
        Training labels encoded as -1 and +1.
    alpha : float
        Regularization parameter. alpha is equal to 1 / C.
    sample_weight : array-like of shape (n_samples,) default=None
        Array of weights that are assigned to individual samples.
        If not provided, then each sample is given unit weight.

    Returns
    -------
    out : float
        Logistic loss.

    References
    ----------
    .. [1] F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O.
       Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Dubourg, J.
       Vanderplas, A. Passos, D. Cournapeau, M. Brucher, M. Perrot, and E.
       Duchesnay. Scikit-learn: Machine Learning in Python. J. Mach. Learn.
       Res., 12:2825–2830, 2011.
    """
    w, c, yz = _intercept_dot(w, X, y)

    if sample_weight is None:
        sample_weight = np.ones(y.shape[0])

    # Logistic loss is the negative of the log of the logistic function.
    out = -np.sum(sample_weight * (-np.logaddexp(0, -yz)))
    out += 0.5 * alpha * np.dot(w, w)
    return out


def _intercept_dot(w, X, y):
    """Computes y * np.dot(X, w). It takes into consideration if the intercept
    should be fit or not.

    This function is a modification from scikit-learn [1]_:

    https://github.com/scikit-learn/scikit-learn/blob/1.0.X/sklearn/linear_model/_logistic.py

    distributed under the BSD 3-Clause License.

    Copyright (c) 2007-2021 The scikit-learn developers.

    All rights reserved.

    The full license text is distributed with scikit-activeml in
    `LICENSES/scikit-learn/COPYING-1.0.X`.

    Parameters
    ----------
    w : ndarray of shape (n_features,) or (n_features + 1,)
        Coefficient vector.
    X : array-like of shape (n_samples, n_features)
        Training data.
    y : np.ndarray of shape (n_samples,)
        Training labels encoded as -1 and +1.

    Returns
    -------
    w : ndarray of shape (n_features,)
        Coefficient vector without the intercept weight (w[-1]) if the
        intercept should be fit. Unchanged otherwise.
    c : float
        The intercept.
    yz : float
        y * np.dot(X, w).

    References
    ----------
    .. [1] F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O.
       Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Dubourg, J.
       Vanderplas, A. Passos, D. Cournapeau, M. Brucher, M. Perrot, and E.
       Duchesnay. Scikit-learn: Machine Learning in Python. J. Mach. Learn.
       Res., 12:2825–2830, 2011.
    """
    c = 0.0
    if w.size == X.shape[1] + 1:
        c = w[-1]
        w = w[:-1]

    z = safe_sparse_dot(X, w) + c
    yz = y * z
    return w, c, yz
