import unittest
from unittest.mock import patch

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
from skactiveml.tests.utils import ParzenWindowClassifierEmbedding


def _embed(X):
    return X[:, ::-1] ** 2 / 10


class _EmbeddingClassifier(SklearnClassifier):
    def predict_proba(self, X, return_embeddings=False):
        probas = super().predict_proba(X)
        return (probas, _embed(X)) if return_embeddings else probas


class _TupleClassifier(SklearnClassifier):
    def predict_proba(self, X):
        return super().predict_proba(X), _embed(X)


class _NanEmbeddingClassifier(SklearnClassifier):
    def predict_proba(self, X):
        return super().predict_proba(X), np.full(X.shape, np.nan)


def _explicit_gradients(probas, V, binary):
    n_samples, n_classes = probas.shape
    if binary:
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
    selected, utilities = [], {}
    for _ in range(min(2 * batch_size, n_cand)):
        current = objective(selected)
        decreases = np.full(n_cand, -np.inf)
        for i in set(range(n_cand)) - set(selected):
            decreases[i] = current - objective(selected + [i])
        selected.append(int(np.argmax(decreases)))
        utilities[selected[-1]] = decreases
    while len(selected) > batch_size:
        objectives = [
            objective(selected[:pos] + selected[pos + 1 :])
            for pos in range(len(selected))
        ]
        del selected[int(np.argmin(objectives))]
    utilities = np.array([utilities[i] for i in selected])
    for k in range(batch_size):
        utilities[k, selected[:k]] = np.nan
    return selected, utilities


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

    def test_init_param_method(self, test_cases=None):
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
        self._test_param("init", "method", test_cases)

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

    def _blobs(self, n_labeled=6, random_state=0, clf_class=SklearnClassifier):
        X, y_true = make_blobs(
            n_samples=24,
            n_features=2,
            centers=3,
            cluster_std=2.0,
            random_state=random_state,
        )
        y = np.full(len(X), MISSING_LABEL)
        y[:n_labeled] = y_true[:n_labeled]
        clf = clf_class(
            LogisticRegression(), classes=[0, 1, 2], random_state=0
        )
        return X, y, clf.fit(X, y)

    def _test_query(self, method, n_labeled, batch_size, lmbda):
        X, y, clf = self._blobs(
            n_labeled=n_labeled,
            random_state=227,
            clf_class=_EmbeddingClassifier,
        )
        probas, V = clf.predict_proba(X, return_embeddings=True)
        is_lbld = ~np.isnan(y)
        cand = np.flatnonzero(~is_lbld)
        if method == "kfac":
            objective = _kfac_objective(
                probas, V, is_lbld, cand, lmbda, batch_size
            )
        else:
            objective = _gradient_objective(
                probas,
                V,
                is_lbld,
                cand,
                method == "binary",
                lmbda,
                batch_size,
            )
        selected, expected_utilities = _brute_force_bait(
            objective, len(cand), batch_size
        )
        qs = Bait(
            lmbda=lmbda,
            method=method,
            clf_embedding_flag_name="return_embeddings",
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
        np.testing.assert_array_equal(query_indices, cand[selected])
        self.assertEqual(utilities.shape, (batch_size, len(X)))
        self.assertTrue(np.isnan(utilities[:, is_lbld]).all())
        np.testing.assert_allclose(
            utilities[:, cand], expected_utilities, rtol=1e-6
        )

    def test_query(self):
        for method in ["full", "binary", "kfac"]:
            for n_labeled, batch_size, lmbda in [(6, 3, 1.0), (0, 2, 0.1)]:
                for chunk_size in [2**20, 1]:
                    with (
                        self.subTest(
                            method=method,
                            n_labeled=n_labeled,
                            chunk_size=chunk_size,
                        ),
                        patch("skactiveml.pool._bait._CHUNK_SIZE", chunk_size),
                    ):
                        self._test_query(method, n_labeled, batch_size, lmbda)

    def test_query_candidate_feature_matrix(self):
        X, y, clf = self._blobs()
        cand = np.flatnonzero(np.isnan(y))
        for method in ["full", "binary", "kfac"]:
            with self.subTest(method=method):
                qs = Bait(method=method, random_state=0)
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
        def query(clf_class, flag):
            X, y, clf = self._blobs(clf_class=clf_class)
            return Bait(clf_embedding_flag_name=flag, random_state=0).query(
                X,
                y,
                clf,
                fit_clf=False,
                batch_size=3,
                return_utilities=True,
            )[1]

        utilities_X = query(SklearnClassifier, None)
        utilities_V = query(_EmbeddingClassifier, "return_embeddings")
        self.assertFalse(np.allclose(utilities_X[0], utilities_V[0]))
        for clf_class, flag, expected in [
            (_EmbeddingClassifier, None, utilities_X),
            (_EmbeddingClassifier, {"return_embeddings": True}, utilities_V),
            (_TupleClassifier, None, utilities_V),
        ]:
            with self.subTest(clf=clf_class.__name__, flag=flag):
                np.testing.assert_array_equal(query(clf_class, flag), expected)

    def test_query_nan_embeddings(self):
        X, y, clf = self._blobs(clf_class=_NanEmbeddingClassifier)
        for method in ["full", "binary", "kfac"]:
            with self.subTest(method=method):
                self.assertRaisesRegex(
                    ValueError,
                    "contains NaN",
                    Bait(method=method).query,
                    X,
                    y,
                    clf,
                    fit_clf=False,
                )
