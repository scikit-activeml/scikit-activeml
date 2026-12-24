"""
Module implementing the pool-based query strategy Batch Active learning via
Information maTrices (BAIT).
"""

import numpy as np
from scipy.linalg import cho_factor, lapack
from sklearn.utils import check_array
from threadpoolctl import threadpool_limits

from ..base import SingleAnnotatorPoolQueryStrategy, SkactivemlClassifier
from ..utils import (
    MISSING_LABEL,
    check_scalar,
    check_type,
    is_labeled,
    rand_argmax,
)
from ._target import _fit_and_resolve_estimator_target_spec


class Bait(SingleAnnotatorPoolQueryStrategy):
    """Batch Active learning via Information maTrices (BAIT)

    This class implements BAIT [1]_, which selects the batch whose Fisher
    information, together with that of the labeled samples, best represents
    the Fisher information of all samples in `X`. With the Fisher information
    `M_S` of the labeled samples and the batch `S` and the Fisher information
    `F` of all samples in `X`, BAIT minimizes `tr((M_S + lmbda * I)^-1 F)`. It
    greedily adds `2 * batch_size` samples (forward selection) and then
    greedily removes `batch_size` of them again (backward pruning).

    BAIT uses the Fisher information with respect to the last linear layer
    of a softmax classifier, whose inputs are the (learned) sample
    representations `v_i`. With the predicted class-membership probabilities
    `p_i`, the Fisher information of a sample is `kron(A_i, v_i v_i^T)` with
    `A_i = diag(p_i) - p_i p_i^T`. `F` is its mean over all samples in `X`, and
    `M_S` is its sum with the weight `1 / (n_labeled + batch_size)` for each
    labeled sample and `batch_size / (n_labeled + batch_size)` for each sample
    of the batch. As in the original code, a sample of the batch thus counts
    `batch_size` times as much as a labeled sample. Algorithm 1 of [1]_
    instead uses the mean over the labeled samples and adds each sample of the
    batch with weight 1.

    With `method="binary"`, BAIT uses the binary approximation of [2]_, which
    replaces the categorical likelihood by a Bernoulli likelihood of the most
    probable class. The Fisher information of a sample becomes
    `p_max * (1 - p_max) * v_i v_i^T`, where `p_max` is the largest predicted
    probability.

    With `method="kfac"`, BAIT approximates the Fisher information by the
    Kronecker product of two factors, as K-FAC [3]_ does: the class factor
    `A`, i.e., the mean of `A_i`, and the representation factor `B`, i.e., the
    mean of `v_i v_i^T`. The factors `A_S` and `B_S` of the labeled samples and
    the batch are the sums of `A_i` and `v_i v_i^T` with the weights of `M_S`.
    BAIT then minimizes
    `tr((A_S + lmbda * I)^-1 A) * tr((B_S + lmbda * I)^-1 B)`. The authors of
    [2]_ developed this variant as a further approximation of BAIT, but
    neither [1]_ nor [2]_ describes it.

    Parameters
    ----------
    lmbda : float > 0, default=1.0
        Regularization added to the diagonal of the Fisher information of the
        labeled samples and the batch. `method="kfac"` adds it to both
        factors.
    method : {"full", "binary", "kfac"}, default="full"
        Fisher information that BAIT uses:

        - `"full"`: the Fisher information with the expectation over all
          classes, as in [1]_. It needs more than
          `16 * (n_classes * n_features)^2` bytes of memory, i.e., 24 GB for
          100 classes and 384 features, and a query can then take hours.
        - `"binary"`: the binary approximation of [2]_. Its cost does not
          depend on the number of classes.
        - `"kfac"`: the Kronecker-factored approximation described above. It
          needs much less memory than `"full"`, but a query can still take
          minutes for 100 classes.
    clf_embedding_flag_name : dict or str or None, default=None
        Flag, which is passed to the `predict_proba` method for getting the
        (learned) sample representations.

        - If `clf_embedding_flag_name is None` and `predict_proba` returns
          only one output, the input samples `X` are used.
        - If `clf_embedding_flag_name is None` and `predict_proba` returns
          two outputs, `(proba, embeddings)` are expected as outputs.
        - If `isinstance(clf_embedding_flag_name, str)`, we call::

            clf.predict_proba(X, **{clf_embedding_flag_name: True})

          and expect `(proba, embeddings)` as output.
        - If `isinstance(clf_embedding_flag_name, dict)`, we call::

            clf.predict_proba(X, **clf_embedding_flag_name)

          and expect `(proba, embeddings)` as output.
    missing_label : scalar or string or np.nan or None, default=np.nan
        Value to represent a missing label.
    random_state : None or int or np.random.RandomState, default=None
        The random state to use. It breaks ties between equally useful
        samples.

    References
    ----------
    .. [1] J. T. Ash, S. Goel, A. Krishnamurthy, and S. Kakade. Gone Fishing:
       Neural Active Learning with Fisher Embeddings. In Adv. Neural Inf.
       Process. Syst., 2021.
    .. [2] D. Huseljic, P. Hahn, M. Herde, L. Rauch, and B. Sick. Fast
       Fishing: Approximating BAIT for Efficient and Scalable Deep Active
       Image Classification. In Jt. Eur. Conf. Mach. Learn. Knowl. Discov.
       Databases, 2024.
    .. [3] J. Martens and R. Grosse. Optimizing Neural Networks with
       Kronecker-factored Approximate Curvature. In Int. Conf. Mach. Learn.,
       2015.
    """

    def __init__(
        self,
        lmbda=1.0,
        method="full",
        clf_embedding_flag_name=None,
        missing_label=MISSING_LABEL,
        random_state=None,
    ):
        self.lmbda = lmbda
        self.method = method
        self.clf_embedding_flag_name = clf_embedding_flag_name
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
        sample_weight: array-like of shape (n_samples,), default=None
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

            Labeled candidates remain eligible and still count as labeled
            samples.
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
            selected sample. The samples are ordered by their forward
            selection. A sample is selected at most once per batch.

            - If `candidates` is `None` or of shape
              `(n_candidates,)`, the indexing refers to the samples in
              `X`.
            - If `candidates` is of shape `(n_candidates, n_features)`,
              the indexing refers to the samples in `candidates`.
        utilities : numpy.ndarray of shape (batch_size, n_samples) or \
                numpy.ndarray of shape (batch_size, n_candidates)
            The utilities of the forward selection step that added the
            respective sample, e.g., `utilities[0]` indicates the utilities
            used for selecting `query_indices[0]`. The utility of a candidate
            is the decrease of BAIT's objective, e.g.,
            `tr((M_S + lmbda * I)^-1 F)`, when adding it to the samples
            selected so far. Steps whose sample was removed by the
            backward pruning are omitted. The utilities of candidates that
            had been selected in an earlier step and were removed by the
            backward pruning are `-np.inf`. Utilities for samples that are no
            candidates and for the samples `query_indices[:k]` in
            `utilities[k]` will be set to np.nan.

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
            self.lmbda,
            "lmbda",
            (int, float),
            min_val=0,
            min_inclusive=False,
        )
        check_type(self.method, "method", str)
        if self.method not in ["full", "binary", "kfac"]:
            raise ValueError(
                "`method` must be 'full', 'binary', or 'kfac', "
                f"got {self.method!r}."
            )
        predict_proba_kwargs = {}
        if self.clf_embedding_flag_name is not None:
            check_type(
                self.clf_embedding_flag_name,
                "clf_embedding_flag_name",
                dict,
                str,
            )
            if isinstance(self.clf_embedding_flag_name, str):
                predict_proba_kwargs = {self.clf_embedding_flag_name: True}
            else:
                predict_proba_kwargs = self.clf_embedding_flag_name

        # Probabilities and representations of the samples in `X` and of the
        # candidates.
        probas_X, V_X = _predict_proba_embed(clf, X, predict_proba_kwargs)
        if mapping is None:
            probas_cand, V_cand = _predict_proba_embed(
                clf, X_cand, predict_proba_kwargs
            )
        else:
            probas_cand, V_cand = probas_X[mapping], V_X[mapping]

        # The weights of the labeled samples and the candidates follow the
        # original implementation.
        is_lbld = is_labeled(y, missing_label=self.missing_label_)
        n_labeled = int(is_lbld.sum())
        weight_lbld = 1 / (n_labeled + batch_size)
        weight_cand = batch_size / (n_labeled + batch_size)
        if self.method == "kfac":
            A_all, B_all = _kfac_factors(probas_X, V_X, 1 / len(X))
            A_sel, B_sel = _kfac_factors(
                probas_X[is_lbld], V_X[is_lbld], weight_lbld
            )
            A_sel.flat[:: len(A_sel) + 1] += self.lmbda
            B_sel.flat[:: len(B_sel) + 1] += self.lmbda
            selected, utilities_cand = _bait_select_kfac(
                probas=probas_cand,
                embeddings=V_cand,
                A_all=A_all,
                B_all=B_all,
                A_sel=A_sel,
                B_sel=B_sel,
                weight=weight_cand,
                batch_size=batch_size,
                random_state=self.random_state_,
            )
        else:
            if self.method == "binary":
                # With `p = [p_max]`, `diag(p) - p p^T` is the Fisher
                # information `p_max * (1 - p_max)` of the Bernoulli
                # likelihood.
                probas_X = probas_X.max(axis=1, keepdims=True)
                probas_cand = probas_cand.max(axis=1, keepdims=True)
            # Only two matrices of the Fisher information's size are kept:
            # `fisher_all` and the inverse `cov_inv` of the regularized Fisher
            # information of the labeled samples and the selected batch.
            fisher_all = _fisher_information(probas_X, V_X, 1 / len(X))
            cov_inv = _fisher_information(
                probas_X[is_lbld], V_X[is_lbld], weight_lbld
            )
            cov_inv.flat[:: len(cov_inv) + 1] += self.lmbda
            cov_inv = _spd_inverse(cov_inv)
            selected, utilities_cand = _bait_select(
                probas=probas_cand,
                embeddings=V_cand,
                fisher_all=fisher_all,
                cov_inv=cov_inv,
                weight=weight_cand,
                batch_size=batch_size,
                random_state=self.random_state_,
            )

        if mapping is not None:
            query_indices = mapping[selected]
            utilities = np.full((batch_size, len(X)), np.nan)
            utilities[:, mapping] = utilities_cand
        else:
            query_indices = selected
            utilities = utilities_cand

        if return_utilities:
            return query_indices, utilities
        else:
            return query_indices


# Maximum number of entries of temporary arrays, which are processed in
# chunks of 8 MB to bound the memory and to fit into the CPU cache.
_CHUNK_SIZE = 2**20


def _predict_proba_embed(clf, X, predict_proba_kwargs):
    """Predicts the probabilities and the sample representations."""
    V = X
    probas = clf.predict_proba(X, **predict_proba_kwargs)
    if isinstance(probas, tuple):
        probas, V = probas
    return (
        check_array(probas, dtype=np.float64),
        check_array(V, dtype=np.float64),
    )


def _fisher_information(probas, V, weight):
    """Computes the weighted sum `weight * sum_i kron(A_i, v_i v_i^T)` with
    `A_i = diag(p_i) - p_i p_i^T` block by block."""
    n_features = V.shape[1]
    n_blocks = probas.shape[1]
    dim = n_blocks * n_features
    fisher = np.empty((dim, dim))
    for a in range(n_blocks):
        rows = slice(a * n_features, (a + 1) * n_features)
        V_a = V * (weight * probas[:, a])[:, None]
        for b in range(a, n_blocks):
            cols = slice(b * n_features, (b + 1) * n_features)
            factors = float(a == b) - probas[:, b]
            fisher[rows, cols] = V_a.T @ (V * factors[:, None])
            fisher[cols, rows] = fisher[rows, cols].T
    return fisher


def _kfac_factors(probas, V, weight):
    """Computes the weighted sums of `A_i = diag(p_i) - p_i p_i^T` and of
    `v_i v_i^T`, i.e., the Kronecker factors of the Fisher information."""
    A = weight * (np.diag(probas.sum(axis=0)) - probas.T @ probas)
    return A, weight * (V.T @ V)


def _spd_inverse(M):
    """Inverts the symmetric positive definite matrix `M` in place."""
    # `M.T` is a Fortran-contiguous view, as LAPACK needs it.
    factor, _ = cho_factor(M.T, overwrite_a=True, check_finite=False)
    M_inv = lapack.dpotri(factor, overwrite_c=True)[0].T
    for i in range(len(M_inv)):
        M_inv[i, i + 1 :] = M_inv[i + 1 :, i]
    return M_inv


def _block_quadratic_forms(embeddings, block_rows, n_blocks):
    """Computes `Q[i, a, b] = v_i^T M[a, b] v_i` for the blocks `M[a, b]` of
    shape `(n_features, n_features)` of a symmetric matrix `M`, where
    `block_rows(a)` returns the rows `M[a, a:]` of shape
    `(n_features, (n_blocks - a) * n_features)`."""
    n_samples, n_features = embeddings.shape
    forms = np.empty((n_samples, n_blocks, n_blocks))
    for a in range(n_blocks):
        rows = block_rows(a)
        for b in range(a, n_blocks):
            block = rows[:, (b - a) * n_features : (b - a + 1) * n_features]
            form = np.einsum("nd,nd->n", embeddings @ block, embeddings)
            forms[:, a, b] = forms[:, b, a] = form
    return forms


def _block_projections(embeddings, Z):
    """Computes `P[i] = kron(I, v_i^T) Z` of shape `(n_blocks, n_cols)`."""
    n_features = embeddings.shape[1]
    n_blocks = Z.shape[0] // n_features
    n_cols = Z.shape[1]
    Z = Z.reshape(n_blocks, n_features, n_cols).transpose(1, 0, 2)
    Z = Z.reshape(n_features, n_blocks * n_cols)
    return (embeddings @ Z).reshape(-1, n_blocks, n_cols)


def _bait_select(
    probas, embeddings, fisher_all, cov_inv, weight, batch_size, random_state
):
    """Greedy forward selection and backward pruning of BAIT.

    The inverse `C = cov_inv` of the regularized Fisher information of the
    labeled samples and the selected candidates is updated in place with the
    Woodbury identity. For each candidate, the quadratic forms
    `S_i = kron(I, v_i^T) C kron(I, v_i)` and
    `T_i = kron(I, v_i^T) C F C kron(I, v_i)` with `F = fisher_all` are
    updated alongside, so that the trace change of a candidate follows from
    `S_i`, `T_i`, and `A_i = weight * (diag(p_i) - p_i p_i^T)`.
    """
    n_cand, n_blocks = probas.shape
    n_features = embeddings.shape[1]
    dim = len(cov_inv)
    eye = np.eye(n_blocks)
    C = cov_inv

    def block_rows_C(a):
        return C[a * n_features : (a + 1) * n_features, a * n_features :]

    def block_rows_CFC(a):
        rows = C[a * n_features : (a + 1) * n_features]
        return (rows @ fisher_all) @ C[:, a * n_features :]

    S = _block_quadratic_forms(embeddings, block_rows_C, n_blocks)
    T = _block_quadratic_forms(embeddings, block_rows_CFC, n_blocks)

    def times_A(M, p):
        # `M @ A` with `A = weight * (diag(p) - p p^T)` for each sample.
        return weight * (M - M @ p[:, :, None]) * p[:, None, :]

    # With several BLAS threads, small inversions can be very slow.
    @threadpool_limits.wrap(limits=1, user_api="blas")
    def trace_changes(indices, sign):
        # Trace decrease `tr(T A (sign * I + S A)^-1)` when adding (`sign=1`)
        # or removing (`sign=-1`) each sample.
        changes = np.empty(len(indices))
        chunk = max(1, _CHUNK_SIZE // n_blocks**2)
        for start in range(0, len(indices), chunk):
            idx = indices[start : start + chunk]
            p = probas[idx]
            inner = np.linalg.inv(sign * eye + times_A(S[idx], p))
            changes[start : start + chunk] = np.einsum(
                "nrs,nsr->n", times_A(T[idx], p), inner
            )
        return changes

    def update(idx, sign):
        # Woodbury update `C <- C - Z W Z^T` when adding (`sign=1`) or
        # removing (`sign=-1`) sample `idx`, with `Z = C kron(I, v)` and
        # `W = A (sign * I + S A)^-1`. With `Y = C F Z - Z W Z^T F Z / 2`,
        # `C F C` changes by `-(Z W Y^T + Y W Z^T)`.
        p = probas[[idx]]
        A = times_A(eye[None], p)[0]
        W = A @ np.linalg.inv(sign * eye + times_A(S[[idx]], p)[0])
        Z = (C.reshape(-1, n_features) @ embeddings[idx]).reshape(dim, -1)
        ZW = Z @ W
        FZ = fisher_all @ Z
        Y = C @ FZ - ZW @ (Z.T @ FZ) / 2
        # In-place updates of `S` and `T` in chunks of candidates.
        chunk = max(1, _CHUNK_SIZE // n_blocks**2)
        for start in range(0, n_cand, chunk):
            sl = slice(start, start + chunk)
            P_Z = _block_projections(embeddings[sl], Z)
            P_Y = _block_projections(embeddings[sl], Y)
            P_ZW = P_Z @ W
            S[sl] -= P_ZW @ P_Z.transpose(0, 2, 1)
            half = P_ZW @ P_Y.transpose(0, 2, 1)
            T[sl] -= half + half.transpose(0, 2, 1)
        # In-place update of `C` in row chunks.
        chunk = max(1, _CHUNK_SIZE // dim)
        for start in range(0, dim, chunk):
            C[start : start + chunk] -= ZW[start : start + chunk] @ Z.T

    return _greedy_selection(
        n_cand, batch_size, trace_changes, update, random_state
    )


def _bait_select_kfac(
    probas,
    embeddings,
    A_all,
    B_all,
    A_sel,
    B_sel,
    weight,
    batch_size,
    random_state,
):
    """Greedy forward selection and backward pruning of BAIT with the
    Kronecker-factored objective `tr(A_sel^-1 A_all) * tr(B_sel^-1 B_all)`.

    Adding (`sign=1`) or removing (`sign=-1`) a candidate changes `A_sel` by
    `sign * weight * A_i`, whose effect on the first trace is computed by
    inverting `A_sel + sign * weight * A_i` for each candidate. It changes
    `B_sel` by the rank-one term `sign * u_i u_i^T` with
    `u_i = sqrt(weight) * v_i`, whose effect on the second trace follows from
    the Sherman-Morrison formula with the scalars `s_i = u_i^T C u_i` and
    `t_i = u_i^T C B_all C u_i` for `C = B_sel^-1`.
    """
    n_cand, n_classes = probas.shape
    eye_classes = np.eye(n_classes)
    U = np.sqrt(weight) * embeddings
    A_sel = A_sel.copy()
    C = np.linalg.inv(B_sel)
    CU = U @ C
    s = np.einsum("nd,nd->n", CU, U)
    t = np.einsum("nd,nd->n", CU @ B_all, CU)
    trace_B = np.einsum("ij,ji->", C, B_all)

    def class_factors(p, sign):
        outer = p[:, :, None] * p[:, None, :]
        return A_sel + sign * weight * (p[:, :, None] * eye_classes - outer)

    # With several BLAS threads, small inversions can be very slow.
    @threadpool_limits.wrap(limits=1, user_api="blas")
    def objective_changes(indices, sign):
        # Decrease of the product of the traces when adding (`sign=1`) or
        # removing (`sign=-1`) each sample.
        trace_A = np.einsum("ij,ji->", np.linalg.inv(A_sel), A_all)
        traces_A = np.empty(len(indices))
        chunk = max(1, _CHUNK_SIZE // n_classes**2)
        for start in range(0, len(indices), chunk):
            idx = indices[start : start + chunk]
            A_inv = np.linalg.inv(class_factors(probas[idx], sign))
            traces_A[start : start + chunk] = np.einsum(
                "nij,ji->n", A_inv, A_all
            )
        traces_B = trace_B - t[indices] / (sign + s[indices])
        return trace_A * trace_B - traces_A * traces_B

    def update(idx, sign):
        nonlocal trace_B
        A_sel[:] = class_factors(probas[idx : idx + 1], sign)[0]
        # Sherman-Morrison update `C <- C - z z^T / d` with `z = C u` and
        # `d = sign + u^T C u`, and the corresponding updates of `s` and `t`.
        z = C @ U[idx]
        d = sign + s[idx]
        q = C @ (B_all @ z)
        h = z @ B_all @ z
        Uz, Uq = U @ z, U @ q
        trace_B -= h / d
        s[:] -= Uz**2 / d
        t[:] += h * Uz**2 / d**2 - 2 * Uz * Uq / d
        C[:] -= np.outer(z, z) / d

    return _greedy_selection(
        n_cand, batch_size, objective_changes, update, random_state
    )


def _greedy_selection(n_cand, batch_size, changes, update, random_state):
    """Greedily adds `2 * batch_size` samples with the largest decrease
    `changes(indices, sign=1)` of the objective, and then removes
    `batch_size` of them again, each time the one whose removal increases the
    objective the least. `update(idx, sign)` adds (`sign=1`) or removes
    (`sign=-1`) a sample."""
    all_indices = np.arange(n_cand)
    n_forward = min(2 * batch_size, n_cand)
    selected, steps = [], []
    forward_utilities = np.full((n_forward, n_cand), np.nan)
    for step in range(n_forward):
        utilities = changes(all_indices, sign=1)
        utilities[selected] = -np.inf
        forward_utilities[step] = utilities
        idx = int(rand_argmax(utilities, random_state=random_state)[0])
        selected.append(idx)
        steps.append(step)
        update(idx, sign=1)

    for _ in range(n_forward - batch_size):
        # The removal with the largest decrease, i.e., the least increase.
        utilities = changes(np.asarray(selected), sign=-1)
        pos = int(rand_argmax(utilities, random_state=random_state)[0])
        update(selected[pos], sign=-1)
        del selected[pos]
        del steps[pos]

    # Only the samples that stay in the batch are marked as selected.
    utilities = forward_utilities[steps]
    for k in range(batch_size):
        utilities[k, selected[:k]] = np.nan
    return np.asarray(selected, dtype=int), utilities
