"""
Module implementing the pool-based query strategy Batch Active learning via
Information maTrices (BAIT).
"""

import numpy as np
from scipy.linalg import cho_factor, lapack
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
    information best represents the Fisher information of all samples. With
    the Fisher information `M_S` of the labeled samples and the batch `S` and
    the Fisher information `F` of all samples, BAIT minimizes
    `tr((M_S + lmbda * I)^-1 F)`. As in the original implementation, it
    greedily adds `2 * batch_size` samples (forward selection) and then
    greedily removes `batch_size` of them again (backward pruning).

    BAIT uses the Fisher information with respect to the last linear layer
    of a softmax classifier, whose inputs are the (learned) sample
    representations `v`. The Fisher information of a sample is the expected
    outer product of the log-likelihood gradients `(e_y - p) ⊗ v`, where `p`
    are the predicted class-membership probabilities, `e_y` is the one-hot
    vector of label `y`, and the expectation is over `y ~ p`. The Fisher
    information matrices therefore have `(n_classes * n_features)^2`
    entries, and computing them costs
    `O(n_samples * n_classes^2 * n_features^2)` operations. This
    implementation keeps two such matrices in memory, i.e., about 24 GB for
    100 classes and 384 features. It never forms the per-sample gradients or
    Fisher information matrices. Instead, it keeps two matrices of shape
    `(n_classes, n_classes)` per candidate and updates them with low-rank
    updates via the Woodbury identity in each greedy step.

    With `fisher_approximation="binary"`, BAIT uses the binary approximation
    of [2]_, which replaces the categorical likelihood by a Bernoulli
    likelihood of the most probable class. The per-sample Fisher
    information becomes `p_max * (1 - p_max) * v v^T`, where `p_max` is the
    largest predicted probability. The Fisher information matrices then have
    `n_features^2` entries, independent of the number of classes, and each
    candidate needs only two scalars.

    With `fisher_approximation="kfac"`, BAIT approximates the Fisher
    information by the Kronecker product of two factors, as K-FAC [3]_ does:
    the class factor `A`, a weighted sum or mean of
    `A_i = diag(p_i) - p_i p_i^T`, and the representation factor `B`, the
    same sum or mean of `v_i v_i^T`. Since
    `tr(kron(A_S, B_S)^-1 kron(A, B)) = tr(A_S^-1 A) * tr(B_S^-1 B)`, BAIT
    then minimizes this product, where `A` and `B` are the means over all
    samples and `A_S` and `B_S` the sums over the labeled samples and the
    batch with the same weights as `M_S`, each with `lmbda * I` added. The
    factors have `n_classes^2` and `n_features^2` entries, and each greedy
    step inverts one matrix of shape `(n_classes, n_classes)` per
    candidate. The authors of [2]_ developed this variant as a further
    approximation of BAIT, but neither [1]_ nor [2]_ describes it. It
    separates the uncertainty `A_i` of a sample from its representation
    `v_i`: a confidently predicted sample still decreases `tr(B_S^-1 B)`,
    whereas it hardly changes the Fisher information of the other variants.

    Parameters
    ----------
    lmbda : float, default=1.0
        Positive regularization added to the Fisher information of the
        labeled samples and the batch before inverting it.
    fisher_approximation : {"full", "binary", "kfac"}, default="full"
        Fisher information that BAIT uses:

        - `"full"`: the Fisher information with the expectation over all
          classes, as in [1]_,
        - `"binary"`: the binary approximation of [2]_,
        - `"kfac"`: the Kronecker-factored approximation described above,
          which extends [2]_.

        The approximations need less memory and computation, especially for
        many classes.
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
        fisher_approximation="full",
        clf_embedding_flag_name=None,
        missing_label=MISSING_LABEL,
        random_state=None,
    ):
        self.lmbda = lmbda
        self.fisher_approximation = fisher_approximation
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

            The Fisher information of all samples is computed over the samples
            in `X`, and the Fisher information of the labeled samples over the
            labeled samples in `X`.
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
            backward pruning are omitted. Utilities for samples that are no
            candidates and for candidates that have already been selected in
            an earlier step will be set to np.nan.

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
        check_type(self.fisher_approximation, "fisher_approximation", str)
        if self.fisher_approximation not in ["full", "binary", "kfac"]:
            raise ValueError(
                "`fisher_approximation` must be 'full', 'binary', or 'kfac', "
                f"got {self.fisher_approximation!r}."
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

        # As in the original implementation, the Fisher information of all
        # samples and of the labeled samples are means, and the selected
        # Fisher information is the mean over the labeled samples and the
        # batch, i.e., each candidate gets the weight `weight_cand`.
        is_lbld = is_labeled(y, missing_label=self.missing_label_)
        n_labeled = int(is_lbld.sum())
        weight_lbld = n_labeled / (n_labeled + batch_size)
        weight_cand = batch_size / (n_labeled + batch_size)
        if self.fisher_approximation == "kfac":
            A_all, B_all = _kfac_factors(probas_X, V_X)
            A_sel, B_sel = np.zeros_like(A_all), np.zeros_like(B_all)
            if n_labeled > 0:
                A_sel, B_sel = _kfac_factors(probas_X[is_lbld], V_X[is_lbld])
            A_sel = weight_lbld * A_sel + self.lmbda * np.eye(len(A_sel))
            B_sel = weight_lbld * B_sel + self.lmbda * np.eye(len(B_sel))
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
            # Only two matrices of the Fisher information's size are kept:
            # `fisher_all` and the inverse `cov_inv` of the regularized Fisher
            # information of the labeled samples and the selected batch.
            binary = self.fisher_approximation == "binary"
            fisher_all = _fisher_information(probas_X, V_X, binary)
            if n_labeled > 0:
                cov_inv = _fisher_information(
                    probas_X[is_lbld], V_X[is_lbld], binary
                )
                cov_inv *= weight_lbld
            else:
                cov_inv = np.zeros_like(fisher_all)
            cov_inv.flat[:: len(cov_inv) + 1] += self.lmbda
            cov_inv = _spd_inverse(cov_inv)
            coefs_cand = _gradient_coefficients(probas_cand, binary)
            coefs_cand *= np.sqrt(weight_cand)
            selected, utilities_cand = _bait_select(
                coefs=coefs_cand,
                embeddings=V_cand,
                fisher_all=fisher_all,
                cov_inv=cov_inv,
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
# chunks to bound the memory beyond the two Fisher-sized matrices.
_CHUNK_SIZE = 2**24


def _predict_proba_embed(clf, X, predict_proba_kwargs):
    """Predicts the probabilities and the sample representations."""
    V = X
    probas = clf.predict_proba(X, **predict_proba_kwargs)
    if isinstance(probas, tuple):
        probas, V = probas
    return (
        np.asarray(probas, dtype=np.float64),
        np.asarray(V, dtype=np.float64),
    )


def _gradient_coefficients(probas, binary):
    """Computes the coefficients of the log-likelihood gradients.

    The weighted gradients of sample `i` are the rows of the Kronecker
    product `kron(B[i], v_i)` of the returned coefficients `B[i]` of shape
    `(n_rows, n_blocks)` and the sample representation `v_i`. Their outer
    products sum to the sample's Fisher information.
    """
    if binary:
        # Bernoulli likelihood of the most probable class, whose Fisher
        # information `p_max * (1 - p_max) * v v^T` has rank one.
        p_max = probas.max(axis=1)
        return np.sqrt(p_max * (1 - p_max)).reshape(-1, 1, 1)
    # Row `k` holds the residual `e_k - p` of label `k`, weighted with the
    # square root of its probability.
    n_classes = probas.shape[1]
    residuals = np.eye(n_classes)[None, :, :] - probas[:, None, :]
    return np.sqrt(probas)[:, :, None] * residuals


def _fisher_information(probas, V, binary):
    """Computes the mean Fisher information `mean_i kron(A_i, v_i v_i^T)`
    block by block, where `A_i = diag(p_i) - p_i p_i^T`, or
    `A_i = p_max * (1 - p_max)` for `binary=True`."""
    n_samples, n_features = V.shape
    if binary:
        p_max = probas.max(axis=1)
        return (V * (p_max * (1 - p_max))[:, None]).T @ V / n_samples
    n_classes = probas.shape[1]
    dim = n_classes * n_features
    fisher = np.empty((dim, dim))
    for a in range(n_classes):
        rows = slice(a * n_features, (a + 1) * n_features)
        V_a = V * (probas[:, a] / n_samples)[:, None]
        for b in range(a, n_classes):
            cols = slice(b * n_features, (b + 1) * n_features)
            weights = float(a == b) - probas[:, b]
            fisher[rows, cols] = V_a.T @ (V * weights[:, None])
            fisher[cols, rows] = fisher[rows, cols].T
    return fisher


def _kfac_factors(probas, V):
    """Computes the means of `A_i = diag(p_i) - p_i p_i^T` and of
    `v_i v_i^T`, i.e., the Kronecker factors of the Fisher information."""
    A = np.diag(probas.mean(axis=0)) - probas.T @ probas / len(probas)
    return A, V.T @ V / len(V)


def _spd_inverse(M):
    """Inverts the symmetric positive definite matrix `M` with a Cholesky
    decomposition, overwriting `M` to avoid copies of its size."""
    # The transpose of the symmetric, C-contiguous `M` is a Fortran-contiguous
    # view of the same matrix, which LAPACK factorizes and inverts in place.
    factor, _ = cho_factor(
        M.T, lower=False, overwrite_a=True, check_finite=False
    )
    M_inv, _ = lapack.dpotri(factor, lower=0, overwrite_c=1)
    # `dpotri` only computes the upper triangle of the Fortran-ordered
    # result, i.e., the lower triangle of its C-ordered transpose.
    M_inv = M_inv.T
    block = 1024
    for start in range(0, len(M_inv), block):
        stop = start + block
        diag = M_inv[start:stop, start:stop]
        diag[np.triu_indices(len(diag), 1)] = diag.T[
            np.triu_indices(len(diag), 1)
        ]
        M_inv[start:stop, stop:] = M_inv[stop:, start:stop].T
    return M_inv


def _block_quadratic_forms(embeddings, block_rows, n_blocks):
    """Computes `Q[i, a, b] = v_i^T M[a, b] v_i` for the blocks `M[a, b]` of
    shape `(n_features, n_features)` of a symmetric matrix `M`, where
    `block_rows(a)` returns the rows `M[a, :]` of shape
    `(n_features, n_blocks * n_features)`."""
    n_samples, n_features = embeddings.shape
    forms = np.empty((n_samples, n_blocks, n_blocks))
    chunk = max(1, _CHUNK_SIZE // (n_blocks * n_features))
    for a in range(n_blocks):
        rows = block_rows(a)
        for start in range(0, n_samples, chunk):
            V = embeddings[start : start + chunk]
            tmp = (V @ rows).reshape(len(V), n_blocks, n_features)
            forms[start : start + chunk, a] = (tmp @ V[:, :, None])[..., 0]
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
    coefs, embeddings, fisher_all, cov_inv, batch_size, random_state
):
    """Greedy forward selection and backward pruning of BAIT.

    The inverse `C = cov_inv` of the regularized Fisher information of the
    labeled samples and the selected candidates is updated in place with the
    Woodbury identity. For each candidate, the quadratic forms
    `S_i = kron(I, v_i^T) C kron(I, v_i)` and
    `T_i = kron(I, v_i^T) C F C kron(I, v_i)` with `F = fisher_all` are
    updated alongside, so that the trace change of a candidate with the
    gradients `G_i = kron(B_i, v_i^T)` follows from the small matrices
    `B_i S_i B_i^T` and `B_i T_i B_i^T`.
    """
    n_cand, n_rows, n_blocks = coefs.shape
    n_features = embeddings.shape[1]
    dim = len(cov_inv)
    eye_rows = np.eye(n_rows)
    C = cov_inv

    def block_rows_C(a):
        return C[a * n_features : (a + 1) * n_features]

    def block_rows_CFC(a):
        return (block_rows_C(a) @ fisher_all) @ C

    S = _block_quadratic_forms(embeddings, block_rows_C, n_blocks)
    T = _block_quadratic_forms(embeddings, block_rows_CFC, n_blocks)

    def trace_changes(indices, sign):
        # Trace decrease `tr(G C F C G^T (sign * I + G C G^T)^-1)` when
        # adding (`sign=1`) or removing (`sign=-1`) the gradients `G` of each
        # sample.
        changes = np.empty(len(indices))
        chunk = max(1, _CHUNK_SIZE // (n_rows * max(n_rows, n_blocks)))
        for start in range(0, len(indices), chunk):
            idx = indices[start : start + chunk]
            B = coefs[idx]
            B_T = B.transpose(0, 2, 1)
            M = B @ S[idx] @ B_T
            N = B @ T[idx] @ B_T
            inner = np.linalg.inv(sign * eye_rows + M)
            changes[start : start + chunk] = np.einsum("nrs,nsr->n", N, inner)
        return changes

    def update(idx, sign):
        # Woodbury update when adding (`sign=1`) or removing (`sign=-1`) the
        # gradients `G = kron(B, v^T)` of sample `idx`:
        # `C <- C - U W U^T` with `U = C G^T = Z B^T`, `Z = C kron(I, v)`,
        # and `W = (sign * I + G C G^T)^-1`. All updates are expressed with
        # `W2 = B^T W B` of shape `(n_blocks, n_blocks)`.
        B = coefs[idx]
        v = embeddings[idx]
        Z = (C.reshape(-1, n_features) @ v).reshape(dim, n_blocks)
        W = np.linalg.inv(sign * eye_rows + B @ S[idx] @ B.T)
        W2 = B.T @ W @ B
        FZ = fisher_all @ Z
        CFZ = C @ FZ
        H2W2 = Z.T @ FZ @ W2
        # In-place updates of `S` and `T` in chunks of candidates.
        chunk = max(1, _CHUNK_SIZE // (n_blocks * n_blocks))
        for start in range(0, n_cand, chunk):
            sl = slice(start, start + chunk)
            P_Z = _block_projections(embeddings[sl], Z)
            P_CFZ = _block_projections(embeddings[sl], CFZ)
            P_ZW2 = P_Z @ W2
            P_Z_T = P_Z.transpose(0, 2, 1)
            S[sl] -= P_ZW2 @ P_Z_T
            T[sl] -= P_ZW2 @ P_CFZ.transpose(0, 2, 1)
            T[sl] -= P_CFZ @ W2 @ P_Z_T
            T[sl] += P_ZW2 @ H2W2 @ P_Z_T
        # In-place update of `C` in row chunks.
        ZW2 = Z @ W2
        chunk = max(1, _CHUNK_SIZE // dim)
        for start in range(0, dim, chunk):
            C[start : start + chunk] -= ZW2[start : start + chunk] @ Z.T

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

    def objective_changes(indices, sign):
        # Decrease of the product of the traces when adding (`sign=1`) or
        # removing (`sign=-1`) each sample.
        trace_A = np.einsum("ij,ji->", np.linalg.inv(A_sel), A_all)
        traces_A = np.empty(len(indices))
        chunk = max(1, _CHUNK_SIZE // n_classes**2)
        for start in range(0, len(indices), chunk):
            idx = indices[start : start + chunk]
            # Many small inversions are slower with multithreaded BLAS.
            with threadpool_limits(limits=1, user_api="blas"):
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
        utilities[selected] = np.nan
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

    return np.asarray(selected, dtype=int), forward_utilities[steps]
