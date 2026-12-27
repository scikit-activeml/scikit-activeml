import unittest
from itertools import product

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans, SpectralClustering
from sklearn.datasets import make_blobs
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.svm import SVC

from skactiveml.classifier import ParzenWindowClassifier, SklearnClassifier
from skactiveml.pool import AlfaMix
from skactiveml.pool._alfa_mix import _loss_gradients
from skactiveml.utils import MISSING_LABEL
from skactiveml.tests.template_query_strategy import (
    TemplateSingleAnnotatorPoolQueryStrategy,
)
from skactiveml.tests.utils import ParzenWindowClassifierTuple

successful_skorch_torch_import = False
try:
    from torch import nn

    from skactiveml.classifier import SkorchClassifier

    successful_skorch_torch_import = True
except ImportError:  # pragma: no cover
    pass


def _logistic_regression_grads(clf, X, y_pred):
    probas = clf.predict_proba(X)
    W = clf.estimator_.coef_
    if len(W) == 1:
        W = np.vstack([np.zeros_like(W), W])
    observed = clf.estimator_.classes_
    one_hot = y_pred[:, None] == observed[None, :]
    return (probas[:, observed] - one_hot) @ W


def _reference_mix_candidates(
    X, y, clf, candidates, batch_size=np.inf, eps=0.2, max_eps=1.0
):
    is_cand = np.zeros(len(candidates), dtype=bool)
    bound = 0.0
    while bound < max_eps:
        bound += eps
        is_cand |= _reference_changes(X, y, clf, candidates, bound)
        if is_cand.sum() > batch_size:
            break
    return candidates[is_cand]


def _reference_changes(X, y, clf, candidates, eps):
    X_cand = X[candidates]
    y_star = clf.predict_proba(X_cand).argmax(axis=1)
    grads = _logistic_regression_grads(clf, X_cand, y_star)
    is_lbld = ~np.isnan(y)
    anchors = [
        X[is_lbld & (y == c)].mean(axis=0)
        for c in clf.classes_
        if (is_lbld & (y == c)).any()
    ]
    if len(anchors) < len(clf.classes_):
        anchors.append(X[is_lbld].mean(axis=0))
    eps = eps / np.sqrt(X.shape[1])
    is_cand = np.zeros(len(X_cand), dtype=bool)
    for anchor in anchors:
        diffs = anchor - X_cand
        alpha = (
            eps
            * np.linalg.norm(diffs, axis=1, keepdims=True)
            * grads
            / np.linalg.norm(grads, axis=1, keepdims=True)
            / (diffs + 1e-8)
        )
        X_mix = alpha * anchor + (1 - alpha) * X_cand
        is_cand |= clf.predict_proba(X_mix).argmax(axis=1) != y_star
    return is_cand


class TestAlfaMix(TemplateSingleAnnotatorPoolQueryStrategy, unittest.TestCase):
    def setUp(self):
        X, y_true = make_blobs(
            n_samples=12, centers=2, cluster_std=4.0, random_state=0
        )
        y = np.full(len(X), MISSING_LABEL)
        y[[np.flatnonzero(y_true == c)[0] for c in [0, 1]]] = [0, 1]
        self.classes = [0, 1]
        self.query_default_params_clf = {
            "X": X,
            "y": y,
            "clf": SklearnClassifier(
                LogisticRegression(), classes=self.classes, random_state=0
            ),
        }
        super().setUp(
            qs_class=AlfaMix,
            init_default_params={
                "cluster_algo_dict": {"random_state": 0, "n_init": 1}
            },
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

    def test_query_param_clf(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (SVC(), TypeError),
            (SklearnClassifier(SVC()), AttributeError),
            (SklearnClassifier(SVC(probability=True)), None),
            (
                SklearnClassifier(LogisticRegression(), classes=self.classes),
                None,
            ),
        ]
        super().test_query_param_clf(test_cases=test_cases)

    def test_init_param_eps(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            ("0.2", TypeError),
            (None, TypeError),
            (0, ValueError),
            (-0.1, ValueError),
            (0.2, None),
            (1, None),
        ]
        self._test_param(
            "init", "eps", test_cases, replace_init_params={"max_eps": 1}
        )

    def test_init_param_max_eps(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            ("1.0", TypeError),
            (None, TypeError),
            (0.1, ValueError),
            (0.2, None),
            (1, None),
        ]
        self._test_param("init", "max_eps", test_cases)

    def test_init_param_clf_grad_func(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (1, TypeError),
            ("string", TypeError),
            (lambda clf, X: X, ValueError),
            (lambda clf, X, y_pred: X[:, :1], ValueError),
            (None, None),
            (_logistic_regression_grads, None),
        ]
        self._test_param("init", "clf_grad_func", test_cases)

    def test_init_param_cluster_algo(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (1, TypeError),
            ("string", TypeError),
            (None, TypeError),
            (SpectralClustering, AttributeError),
            (AlfaMix, TypeError),
            (MiniBatchKMeans, None),
            (KMeans, None),
        ]
        self._test_param(
            "init",
            "cluster_algo",
            test_cases,
            replace_init_params={"random_state": 0},
        )

    def test_init_param_cluster_algo_dict(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (1, TypeError),
            ("string", TypeError),
            (None, None),
            ({}, None),
            ({"n_init": "auto", "random_state": 0}, None),
        ]
        self._test_param("init", "cluster_algo_dict", test_cases)

    def test_init_param_n_cluster_param_name(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (1, TypeError),
            ("string", TypeError),
            (None, TypeError),
            ("n_clusters", None),
        ]
        self._test_param("init", "n_cluster_param_name", test_cases)

    def _blobs(self, labeled_classes=(0, 1, 2), random_state=0):
        X, y_true = make_blobs(
            n_samples=60,
            n_features=3,
            centers=3,
            cluster_std=2.5,
            random_state=random_state,
        )
        y = np.full(len(X), MISSING_LABEL)
        for c in labeled_classes:
            idx = np.flatnonzero(y_true == c)[:3]
            y[idx] = c
        clf = SklearnClassifier(
            LogisticRegression(), classes=[0, 1, 2], random_state=0
        )
        return X, y, clf.fit(X, y)

    def test_loss_gradients(self):
        X, y, clf = self._blobs()
        probas = clf.predict_proba(X)
        y_star = probas.argmax(axis=1)
        grads = _loss_gradients(clf, X, y_star)
        expected = (probas - np.eye(3)[y_star]) @ clf.estimator_.coef_
        np.testing.assert_allclose(grads, expected, rtol=1e-5, atol=1e-8)
        X_32 = X.astype(np.float32)
        probas_32 = clf.predict_proba(X_32)
        expected_32 = (probas_32 - np.eye(3)[y_star]) @ clf.estimator_.coef_
        grads_32 = _loss_gradients(clf, X_32, y_star)
        np.testing.assert_allclose(grads_32, expected_32, rtol=1e-3, atol=1e-4)
        grads_int = _loss_gradients(clf, np.round(X).astype(int), y_star)
        self.assertEqual(grads_int.dtype, np.float64)

    @unittest.skipUnless(successful_skorch_torch_import, "skorch is missing")
    def test_unfitted_network(self):
        X, y, _ = self._blobs()
        clf = SkorchClassifier(
            module=nn.Linear(3, 3),
            criterion=nn.CrossEntropyLoss,
            classes=[0, 1, 2],
        ).initialize()
        query_indices = AlfaMix(random_state=0).query(
            X, y, clf, fit_clf=False, batch_size=3
        )
        self.assertEqual(len(set(query_indices)), 3)
        probas = clf.predict_proba(X)
        y_star = probas.argmax(axis=1)
        weights = clf.neural_net_.module_.weight.detach().numpy()
        np.testing.assert_allclose(
            _loss_gradients(clf, X, y_star),
            (probas - np.eye(3)[y_star]) @ weights,
            rtol=0,
            atol=1e-3,
        )

    def test_query_keeps_dtype_of_samples(self):
        X, y, _ = self._blobs()
        dtypes = set()

        class Classifier(ParzenWindowClassifier):
            def predict_proba(self, X):
                dtypes.add(X.dtype)
                return super().predict_proba(X)

        clf = Classifier(classes=[0, 1, 2])
        AlfaMix(random_state=0).query(X.astype(np.float32), y, clf)
        self.assertEqual(dtypes, {np.dtype(np.float32)})

    def test_query(self):
        cluster_algo_dict = {"random_state": 0, "n_init": 1}
        for labeled_classes, batch_size, eps, max_eps, grad_func in product(
            [(0, 1, 2), (0, 1)],
            [2, 5],
            [0.2, 0.05],
            [0.2, 1.0],
            [None, _logistic_regression_grads],
        ):
            with self.subTest(
                labeled_classes=labeled_classes,
                batch_size=batch_size,
                eps=eps,
                max_eps=max_eps,
                grad_func=grad_func,
            ):
                X, y, clf = self._blobs(labeled_classes=labeled_classes)
                cand = np.flatnonzero(np.isnan(y))
                mix_cand = _reference_mix_candidates(
                    X, y, clf, cand, batch_size, eps, max_eps
                )
                self.assertGreater(len(mix_cand), batch_size)
                kmeans = KMeans(n_clusters=batch_size, **cluster_algo_dict)
                dist = kmeans.fit_transform(normalize(X[mix_cand]))
                labels = dist.argmin(axis=1)
                expected = []
                for b in range(batch_size):
                    dist_b = dist[labels == b, b]
                    is_closest = np.isclose(dist_b, dist_b.min())
                    expected.append(set(mix_cand[labels == b][is_closest]))
                qs = AlfaMix(
                    eps=eps,
                    max_eps=max_eps,
                    clf_grad_func=grad_func,
                    cluster_algo_dict=cluster_algo_dict,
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
                for idx, closest in zip(query_indices, expected):
                    self.assertIn(idx, closest)
                self.assertEqual(utilities.shape, (batch_size, len(X)))
                self.assertTrue(np.isnan(utilities[:, ~np.isnan(y)]).all())
                no_mix_cand = np.setdiff1d(cand, mix_cand)
                self.assertTrue(np.isneginf(utilities[:, no_mix_cand]).all())

                is_lbld = ~np.isnan(y)
                query_indices_mat = qs.query(
                    X[is_lbld],
                    y[is_lbld],
                    clf,
                    fit_clf=False,
                    candidates=X[cand],
                    batch_size=batch_size,
                )
                for idx, closest in zip(cand[query_indices_mat], expected):
                    self.assertIn(idx, closest)

    def test_query_few_candidates(self):
        X, y, clf = self._blobs()
        cand = np.flatnonzero(np.isnan(y))
        mix_cand = _reference_mix_candidates(X, y, clf, cand, max_eps=0.4)
        batch_size = len(mix_cand) + 3
        self.assertLess(batch_size, len(cand))
        qs = AlfaMix(max_eps=0.4, random_state=0)
        query_indices, utilities = qs.query(
            X,
            y,
            clf,
            fit_clf=False,
            batch_size=batch_size,
            return_utilities=True,
        )
        self.assertEqual(
            set(query_indices[: len(mix_cand)]), set(mix_cand.tolist())
        )
        self.assertEqual(len(set(query_indices)), batch_size)
        for b in range(len(mix_cand), batch_size):
            is_zero = utilities[b] == 0
            self.assertEqual(
                set(np.flatnonzero(is_zero)),
                set(cand.tolist()) - set(query_indices[:b].tolist()),
            )

    def test_query_without_mix_candidates(self):
        X, y, _ = self._blobs()
        y_none = np.full(len(X), MISSING_LABEL)
        clf_none = SklearnClassifier(LogisticRegression(), classes=[0, 1, 2])
        clf_const = SklearnClassifier(
            DummyClassifier(strategy="prior"), classes=[0, 1, 2]
        )
        for y_query, clf in [(y_none, clf_none), (y, clf_const)]:
            query_indices, utilities = AlfaMix(random_state=0).query(
                X, y_query, clf, batch_size=3, return_utilities=True
            )
            self.assertEqual(len(set(query_indices)), 3)
            self.assertTrue(np.isnan(y_query[query_indices]).all())
            is_cand = np.isnan(y_query)
            self.assertTrue((utilities[0, is_cand] == 0).all())

    def test_query_tuple_output(self):
        X = np.linspace(0, 1, 20).reshape(10, 2)
        y = np.hstack([[0, 1], np.full(8, MISSING_LABEL)])
        qs = AlfaMix(
            cluster_algo_dict={"random_state": 0, "n_init": 1},
            random_state=0,
        )
        query_indices, utilities = qs.query(
            X,
            y,
            ParzenWindowClassifier(classes=self.classes),
            batch_size=2,
            return_utilities=True,
        )
        query_indices_tuple, utilities_tuple = qs.query(
            X,
            y,
            ParzenWindowClassifierTuple(classes=self.classes),
            batch_size=2,
            return_utilities=True,
        )
        np.testing.assert_array_equal(query_indices, query_indices_tuple)
        np.testing.assert_array_equal(utilities, utilities_tuple)
