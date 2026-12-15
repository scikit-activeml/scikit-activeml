import unittest

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from skactiveml.classifier import ParzenWindowClassifier, SklearnClassifier
from skactiveml.pool import Bait
from skactiveml.utils import MISSING_LABEL
from skactiveml.tests.template_query_strategy import (
    TemplateSingleAnnotatorPoolQueryStrategy,
)
from skactiveml.tests.utils import (
    ParzenWindowClassifierEmbedding,
    ParzenWindowClassifierTuple,
)


def _explicit_gradients(probas, V, binary):
    """Builds the weighted log-likelihood gradients explicitly, as the
    original implementation and the Fast Fishing implementation do."""
    n_samples, n_classes = probas.shape
    if binary:
        # Rank-two gradients of the Bernoulli likelihood of the most probable
        # class, weighted with the square roots of `(p_max, 1 - p_max)`.
        p_max = probas.max(axis=1)
        factors = np.stack(
            [np.sqrt(p_max) * (1 - p_max), -np.sqrt(1 - p_max) * p_max],
            axis=1,
        )
        return factors[:, :, None] * V[:, None, :]
    gradients = np.zeros((n_samples, n_classes, n_classes * V.shape[1]))
    for i in range(n_samples):
        for k in range(n_classes):
            residual = np.eye(n_classes)[k] - probas[i]
            gradients[i, k] = np.sqrt(probas[i, k]) * np.kron(residual, V[i])
    return gradients


def _gradient_objective(probas, V, is_lbld, cand, binary, lmbda, batch_size):
    """BAIT's objective `tr((M_S + lmbda * I)^-1 F)` with explicit
    gradients."""
    G = _explicit_gradients(probas, V, binary)
    fisher_all = np.einsum("nri,nrj->ij", G, G) / len(G)
    n_labeled = int(is_lbld.sum())
    M_0 = lmbda * np.eye(len(fisher_all))
    if n_labeled > 0:
        G_lbld = G[is_lbld]
        fisher_lbld = np.einsum("nri,nrj->ij", G_lbld, G_lbld) / n_labeled
        M_0 = M_0 + fisher_lbld * n_labeled / (n_labeled + batch_size)
    G_cand = G[cand] * np.sqrt(batch_size / (n_labeled + batch_size))

    def objective(selected):
        M = M_0 + sum((G_cand[i].T @ G_cand[i] for i in selected), 0 * M_0)
        return np.trace(np.linalg.solve(M, fisher_all))

    return objective


def _kfac_objective(probas, V, is_lbld, cand, lmbda, batch_size):
    """BAIT's Kronecker-factored objective `tr(A_S^-1 A) * tr(B_S^-1 B)`
    with explicit per-sample factors."""
    A = np.array([np.diag(p) - np.outer(p, p) for p in probas])
    B = np.array([np.outer(v, v) for v in V])
    n_labeled = int(is_lbld.sum())
    weight_lbld = 1 / (n_labeled + batch_size)
    weight_cand = batch_size / (n_labeled + batch_size)
    A_0 = lmbda * np.eye(A.shape[1]) + weight_lbld * A[is_lbld].sum(axis=0)
    B_0 = lmbda * np.eye(B.shape[1]) + weight_lbld * B[is_lbld].sum(axis=0)

    def objective(selected):
        A_S = A_0 + weight_cand * A[cand[selected]].sum(axis=0)
        B_S = B_0 + weight_cand * B[cand[selected]].sum(axis=0)
        trace_A = np.trace(np.linalg.solve(A_S, A.mean(axis=0)))
        trace_B = np.trace(np.linalg.solve(B_S, B.mean(axis=0)))
        return trace_A * trace_B

    return objective


def _brute_force_bait(objective, n_cand, batch_size):
    """Greedy forward selection and backward pruning with explicit
    objectives."""
    selected, first_decreases = [], None
    for _ in range(min(2 * batch_size, n_cand)):
        current = objective(selected)
        decreases = np.full(n_cand, -np.inf)
        for i in set(range(n_cand)) - set(selected):
            decreases[i] = current - objective(selected + [i])
        if first_decreases is None:
            first_decreases = decreases
        selected.append(int(np.argmax(decreases)))
    forward = list(selected)
    while len(selected) > batch_size:
        objectives = [
            objective(selected[:pos] + selected[pos + 1 :])
            for pos in range(len(selected))
        ]
        del selected[int(np.argmin(objectives))]
    return selected, forward, first_decreases


class TestBait(TemplateSingleAnnotatorPoolQueryStrategy, unittest.TestCase):
    def setUp(self):
        X = np.linspace(0, 1, 20).reshape(10, 2)
        y = np.hstack([[0, 1], np.full(8, MISSING_LABEL)])
        self.classes = [0, 1]
        self.query_default_params_clf = {
            "X": X,
            "y": y,
            "clf": ParzenWindowClassifier(
                classes=self.classes, random_state=42
            ),
        }
        self.query_default_params_clf_embedding = {
            "X": X,
            "y": y,
            "clf": ParzenWindowClassifierEmbedding(classes=self.classes),
        }
        super().setUp(
            qs_class=Bait,
            init_default_params={},
            query_default_params_clf=self.query_default_params_clf,
        )

    def test_target_contract(self):
        self._test_classification_target_contract(
            frozenset(
                {("classification", "single-output", "single-annotator")}
            ),
        )

    def test_fitted_multilabel_classifier_rejected(self):
        self._test_fitted_multilabel_classifier_rejection()

    def test_query_param_clf(self):
        add_test_cases = [
            (SVC(), TypeError),
            (SklearnClassifier(SVC()), AttributeError),
            (SklearnClassifier(SVC(probability=True)), None),
            (
                SklearnClassifier(LogisticRegression(), classes=self.classes),
                None,
            ),
        ]
        super().test_query_param_clf(test_cases=add_test_cases)

    def test_init_param_lmbda(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            ("1", TypeError),
            (None, TypeError),
            (0, ValueError),
            (-1.0, ValueError),
            (1e-2, None),
            (1, None),
        ]
        self._test_param("init", "lmbda", test_cases)

    def test_init_param_fisher_approximation(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (1, TypeError),
            (None, TypeError),
            (True, TypeError),
            ("exp", ValueError),
            ("full", None),
            ("binary", None),
            ("kfac", None),
        ]
        self._test_param("init", "fisher_approximation", test_cases)

    def test_init_param_clf_embedding_flag_name(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (1, TypeError),
            (None, None),
            (False, TypeError),
            (True, TypeError),
            ("return_embeddings", None),
            ({"return_embeddings": True}, None),
            ({"test": True}, TypeError),
        ]
        self._test_param(
            "init",
            "clf_embedding_flag_name",
            replace_query_params=self.query_default_params_clf_embedding,
            test_cases=test_cases,
        )

    def _blobs(self, n_labeled=6, random_state=0):
        X, y_true = make_blobs(
            n_samples=24,
            n_features=2,
            centers=3,
            cluster_std=2.0,
            random_state=random_state,
        )
        y = np.full(len(X), MISSING_LABEL)
        y[:n_labeled] = y_true[:n_labeled]
        clf = SklearnClassifier(
            LogisticRegression(), classes=[0, 1, 2], random_state=0
        )
        return X, y, clf.fit(X, y)

    def test_query(self):
        # The selections and the utilities of the first forward step match
        # a brute-force implementation with explicit gradients and traces.
        for approx in ["full", "binary", "kfac"]:
            for n_labeled, batch_size, lmbda in [(6, 3, 1.0), (0, 2, 0.1)]:
                with self.subTest(approx=approx, n_labeled=n_labeled):
                    X, y, clf = self._blobs(n_labeled=n_labeled)
                    probas = clf.predict_proba(X)
                    is_lbld = ~np.isnan(y)
                    cand = np.flatnonzero(~is_lbld)
                    if approx == "kfac":
                        objective = _kfac_objective(
                            probas, X, is_lbld, cand, lmbda, batch_size
                        )
                    else:
                        objective = _gradient_objective(
                            probas,
                            X,
                            is_lbld,
                            cand,
                            approx == "binary",
                            lmbda,
                            batch_size,
                        )
                    selected, forward, decreases = _brute_force_bait(
                        objective, len(cand), batch_size
                    )
                    qs = Bait(
                        lmbda=lmbda,
                        fisher_approximation=approx,
                        random_state=0,
                    )
                    query_indices, utilities = qs.query(
                        X,
                        y,
                        clf,
                        fit_clf=False,
                        batch_size=batch_size,
                        return_utilities=True,
                    )
                    np.testing.assert_array_equal(
                        query_indices, cand[selected]
                    )
                    self.assertEqual(utilities.shape, (batch_size, len(X)))
                    self.assertTrue(np.isnan(utilities[:, is_lbld]).all())
                    if forward[0] in selected:
                        np.testing.assert_allclose(
                            utilities[0, cand], decreases, rtol=1e-6
                        )
                    for k, idx in enumerate(query_indices):
                        self.assertEqual(
                            np.nanargmax(utilities[k]),
                            idx,
                        )
                        self.assertTrue(
                            np.isnan(utilities[k, query_indices[:k]]).all()
                        )

    def test_query_candidate_feature_matrix(self):
        # Candidates given as a feature matrix select the same samples, whose
        # indices then refer to the candidates.
        X, y, clf = self._blobs()
        cand = np.flatnonzero(np.isnan(y))
        for approx in ["full", "binary", "kfac"]:
            with self.subTest(approx=approx):
                qs = Bait(fisher_approximation=approx, random_state=0)
                query_indices, utilities = qs.query(
                    X,
                    y,
                    clf,
                    fit_clf=False,
                    batch_size=3,
                    return_utilities=True,
                )
                query_indices_mat, utilities_mat = qs.query(
                    X,
                    y,
                    clf,
                    fit_clf=False,
                    candidates=X[cand],
                    batch_size=3,
                    return_utilities=True,
                )
                np.testing.assert_array_equal(
                    cand[query_indices_mat], query_indices
                )
                np.testing.assert_allclose(utilities_mat, utilities[:, cand])

    def test_query_embeddings(self):
        # Representations returned by the classifier replace `X`.
        X = np.linspace(0, 1, 20).reshape(10, 2)
        y = np.hstack([[0, 1], np.full(8, MISSING_LABEL)])
        classes = [0, 1]
        reference = Bait(random_state=0).query(
            X, y, ParzenWindowClassifier(classes=classes), batch_size=3
        )
        for clf, flag in [
            (ParzenWindowClassifierEmbedding(classes=classes), None),
            (
                ParzenWindowClassifierEmbedding(classes=classes),
                "return_embeddings",
            ),
            (
                ParzenWindowClassifierEmbedding(classes=classes),
                {"return_embeddings": True},
            ),
            (ParzenWindowClassifierTuple(classes=classes), None),
        ]:
            with self.subTest(clf=type(clf).__name__, flag=flag):
                query_indices = Bait(
                    clf_embedding_flag_name=flag, random_state=0
                ).query(X, y, clf, batch_size=3)
                np.testing.assert_array_equal(query_indices, reference)
