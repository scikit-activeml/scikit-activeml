import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
from scipy.interpolate import griddata
from scipy.optimize import brentq, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from skactiveml.classifier import SklearnClassifier, ParzenWindowClassifier
from skactiveml.pool import EpistemicUncertaintySampling
from skactiveml.pool._epistemic_uncertainty_sampling import (
    _interpolate,
    _pwc_ml_1,
    _pwc_ml_0,
    _epistemic_uncertainty_pwc,
    _loglike_logreg,
    _pi_h,
    _epistemic_uncertainty_logreg,
    _theta,
)
from skactiveml.tests.template_query_strategy import (
    TemplateSingleAnnotatorPoolQueryStrategy,
)
from skactiveml.utils import MISSING_LABEL


class TestEpistemicUncertaintySampling(
    TemplateSingleAnnotatorPoolQueryStrategy, unittest.TestCase
):
    def setUp(self):
        self.random_state = 1
        self.candidates = np.array([[8, 1], [9, 1], [5, 1]])
        self.X = np.array([[1, 2], [5, 8], [8, 4], [5, 4]])
        self.y = np.array([0, 0, 1, 1])
        self.y_MISSING_LABEL = np.array(
            [MISSING_LABEL, MISSING_LABEL, MISSING_LABEL, MISSING_LABEL]
        )
        self.classes = [0, 1]
        self.clf = ParzenWindowClassifier(
            classes=self.classes, random_state=self.random_state
        )
        self.kwargs = dict(candidates=self.candidates, X=self.X, y=self.y)
        self.kwargs_MISSING_LABEL = dict(
            candidates=self.candidates, X=self.X, y=self.y_MISSING_LABEL
        )

        query_default_params_clf = {
            "X": np.array([[1, 2], [5, 8], [8, 4], [5, 4]]),
            "y": np.array([0, 1, MISSING_LABEL, MISSING_LABEL]),
            "clf": ParzenWindowClassifier(
                random_state=42, classes=self.classes
            ),
        }
        super().setUp(
            qs_class=EpistemicUncertaintySampling,
            init_default_params={},
            query_default_params_clf=query_default_params_clf,
        )

    def test_fitted_multilabel_classifier_rejected(self):
        self._test_fitted_multilabel_classifier_rejection()

    def test_init_param_precompute(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [(None, TypeError), ([], TypeError), (0, TypeError)]
        self._test_param("init", "precompute", test_cases)

    def test_query_param_clf(self):
        add_test_cases = [
            (LogisticRegression(), TypeError),
            (
                SklearnClassifier(
                    DecisionTreeClassifier(), classes=self.classes
                ),
                TypeError,
            ),
            (
                SklearnClassifier(LogisticRegression(), classes=self.classes),
                None,
            ),
            (SklearnClassifier(LogisticRegression()), None),
            (ParzenWindowClassifier(), None),
        ]
        super().test_query_param_clf(test_cases=add_test_cases)

    def test_query_param_sample_weight(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        X = self.query_default_params_clf["X"]
        test_cases += [
            ("string", ValueError),
            (X, ValueError),
            (np.empty((len(X) - 1)), ValueError),
        ]
        super().test_query_param_sample_weight(test_cases)

    # tests for epistemic ParzenWindowClassifier
    def test_interpolate(self):
        interpolated = _interpolate(
            np.array([[0, 0], [1, 1]]), np.array([[0.5, 0.5]])
        )
        np.testing.assert_array_equal(interpolated, np.array([0.5]))

    def test_precompute_reuse_growth_and_toggle(self):
        X = np.zeros((6, 2))
        y = np.array([0, 0, 1, 1, np.nan, np.nan])
        clf = ParzenWindowClassifier(classes=[0, 1]).fit(
            X, y, sample_weight=np.full(6, 0.7)
        )
        qs = EpistemicUncertaintySampling(precompute=True, random_state=0)
        query_params = dict(
            X=X, y=y, clf=clf, fit_clf=False, return_utilities=True
        )
        module = "skactiveml.pool._epistemic_uncertainty_sampling"
        with patch(
            f"{module}.minimize_scalar", wraps=minimize_scalar
        ) as optimize:
            first = qs.query(**query_params)
            interpolator = qs._interpolation_cache["interpolator"]
            table = qs._precompute_array.copy()
            self.assertEqual(optimize.call_count, 2 * table.size)
            optimize.reset_mock()
            repeated = qs.query(**query_params)
            self.assertEqual(optimize.call_count, 0)
            self.assertIs(
                qs._interpolation_cache["interpolator"], interpolator
            )
            for expected, actual in zip(first, repeated):
                np.testing.assert_array_equal(expected, actual)

            clf.fit(X, y, sample_weight=np.full(6, 1.7))
            qs.query(**query_params)
            self.assertIsNot(
                qs._interpolation_cache["interpolator"], interpolator
            )
            self.assertEqual(
                optimize.call_count,
                2 * (qs._precompute_array.size - table.size),
            )
            np.testing.assert_array_equal(
                qs._precompute_array[: table.shape[0], : table.shape[1]],
                table,
            )

            optimize.reset_mock()
            qs.set_params(precompute=False)
            direct = qs.query(**query_params)
            self.assertEqual(optimize.call_count, 4)
            expected = EpistemicUncertaintySampling(random_state=0).query(
                **query_params
            )
            for expected_part, actual in zip(expected, direct):
                np.testing.assert_array_equal(expected_part, actual)

            optimize.reset_mock()
            qs.set_params(precompute=True)
            qs.query(**query_params)
            self.assertEqual(optimize.call_count, 0)

    def test_interpolate_preserves_triangular_interpolation(self):
        rng = np.random.RandomState(0)
        for shape in [(2, 2), (3, 5), (6, 4)]:
            table = rng.uniform(size=shape)
            freq = rng.uniform(size=(20, 2)) * (np.array(shape) - 1)
            points = np.indices(shape).reshape(2, -1).T
            expected = griddata(points, table.ravel(), freq, method="linear")
            np.testing.assert_array_equal(_interpolate(table, freq), expected)
            cache = {}
            _interpolate(table, freq[:1], cache)
            np.testing.assert_array_equal(
                _interpolate(table, freq, cache), expected
            )

    def test_precompute_candidate_subsets_match_fresh_queries(self):
        X = np.array(
            [[1, 0], [0, 1], [0.2, 0.7], [1.2, 1.7], [2.1, 2.1], [2, 0.5]]
        )
        y = np.array([0, 1, np.nan, np.nan, np.nan, np.nan])
        clf = ParzenWindowClassifier(classes=[0, 1], metric="linear").fit(X, y)
        qs = EpistemicUncertaintySampling(precompute=True, random_state=0)
        for candidates, retained_shape in [
            ([2, 3], (3, 3)),
            ([5], (4, 3)),
            (None, (4, 4)),
            ([2, 3], (4, 4)),
            ([2], (4, 4)),
            ([4], (4, 4)),
            (None, (4, 4)),
        ]:
            with self.subTest(candidates=candidates):
                params = dict(
                    X=X,
                    y=y,
                    clf=clf,
                    fit_clf=False,
                    candidates=candidates,
                    return_utilities=True,
                )
                actual = qs.query(**params)
                expected = EpistemicUncertaintySampling(
                    precompute=True, random_state=0
                ).query(**params)
                for expected_part, actual_part in zip(expected, actual):
                    np.testing.assert_array_equal(actual_part, expected_part)
                self.assertEqual(qs._precompute_array.shape, retained_shape)

    def test_pwc_ml_1(self):
        self.assertEqual(1.0, -_pwc_ml_1(None, 0.0, 0.0))
        self.assertEqual(0.0, -_pwc_ml_1(1, 0.5, 0.8))
        self.assertAlmostEqual(0.36, -_pwc_ml_1(0.9, 1, 1))
        self.assertEqual(-0.8, -_pwc_ml_1(0.1, 1, 1))

    def test_pwc_ml_0(self):
        self.assertEqual(1.0, -_pwc_ml_0(None, 0.0, 0.0))
        self.assertEqual(-1.0, -_pwc_ml_0(1, 0.5, 0.8))
        self.assertAlmostEqual(0.36, -_pwc_ml_0(0.1, 1, 1))
        self.assertEqual(-0.8, -_pwc_ml_0(0.9, 1, 1))

    def test_epistemic_uncertainty_pwc(self):
        freq = np.empty((121, 2))
        for n in range(11):
            for p in range(11):
                freq[n * 11 + p] = n, p

        indices = [39, 27, 18, 68, 20]
        expected = np.array(
            [
                0.23132135217407046,
                0.22057583593855598,
                0.056099946963575974,
                0.16316360415548017,
                0.021220951860586187,
            ]
        )

        utilities, arr = _epistemic_uncertainty_pwc(freq, None)
        self.assertEqual(utilities.shape, (121,))
        np.testing.assert_allclose(expected, utilities[indices])
        _epistemic_uncertainty_pwc(np.array([[2.5, 1.5]]), None)

        val_utilities = utilities
        precompute_array = np.full((1, 1), np.nan)

        utilities, precompute_array = _epistemic_uncertainty_pwc(
            freq, precompute_array
        )
        np.testing.assert_array_equal(val_utilities, utilities)
        np.testing.assert_array_equal(
            val_utilities, precompute_array[:11, :11].flatten()
        )

        class Dummy_PWC(ParzenWindowClassifier):
            def predict_freq(self, X):
                return freq

        qs = EpistemicUncertaintySampling(precompute=True)
        query_params = deepcopy(self.query_default_params_clf)
        query_params["return_utilities"] = True
        query_params["candidates"] = np.zeros_like(freq)
        query_params["clf"] = Dummy_PWC(classes=self.classes)
        _, utilities = qs.query(**query_params)
        np.testing.assert_array_equal(val_utilities, utilities[0])

        qs = EpistemicUncertaintySampling()
        query_params["clf"] = ParzenWindowClassifier(classes=[0, 1, 2])
        self.assertRaises(ValueError, qs.query, **query_params)

    def test_pwc_large_frequencies(self):
        freq = np.array(
            [[0, 0], [1000, 1000], [1000, 800], [1000, 0], [0, 1000]]
        )
        expected_balanced = brentq(
            lambda support: (1 - support**2) ** 1000 - support, 0, 1
        )
        with np.errstate(divide="raise", invalid="raise"):
            utilities, _ = _epistemic_uncertainty_pwc(freq)
            swapped, _ = _epistemic_uncertainty_pwc(freq[:, ::-1])
        self.assertTrue(np.isfinite(utilities).all())
        self.assertTrue(((0 <= utilities) & (utilities <= 1)).all())
        self.assertEqual(utilities[0], 1)
        self.assertAlmostEqual(utilities[1], expected_balanced, delta=2e-5)
        np.testing.assert_allclose(utilities, swapped, atol=1e-10)

        X = np.zeros((3, 1))
        _, actual = EpistemicUncertaintySampling(random_state=0).query(
            X,
            [0, 1, np.nan],
            ParzenWindowClassifier(),
            sample_weight=[1000, 1000, 1],
            return_utilities=True,
        )
        self.assertAlmostEqual(actual[0, 2], expected_balanced, delta=2e-5)

    def test_precompute_large_frequencies(self):
        freq = np.array([[1000, 1000]])
        table = np.zeros((1001, 1001))
        table[1000, 1000] = np.nan
        expected = brentq(
            lambda support: (1 - support**2) ** 1000 - support, 0, 1
        )
        module = "skactiveml.pool._epistemic_uncertainty_sampling"
        with (
            patch(f"{module}._interpolate"),
            np.errstate(divide="raise", invalid="raise"),
        ):
            _, actual = _epistemic_uncertainty_pwc(freq, table)
        self.assertAlmostEqual(actual[1000, 1000], expected, delta=2e-5)

    # tests for epistemic logistic regression
    def test_loglike_logreg(self):
        w = np.array([0, 0])
        X = np.array([[0]])
        y = np.array([-1])
        self.assertEqual(0, _loglike_logreg(None, X=[], y=[]))
        self.assertEqual(2.0, np.exp(_loglike_logreg(w=w, X=X, y=y)))

    def test_pi_h(self):
        w = np.array([0, 0])
        X = np.array([[3]])
        y = np.array([1])
        expected = np.exp(-_loglike_logreg(w, X, y))

        # A zero reference loss corresponds to a likelihood of one.
        self.assertEqual(expected, _pi_h(w, 0, X, y))
        self.assertEqual(2 ** -len(X), _pi_h(w, 0, X, y))

    def test_pi_h_matches_likelihood_ratio(self):
        X = np.array([[-2.0], [0.5], [1.0]])
        y = np.array([-1, 1, 1])
        w_ml = np.array([0.7, 0.1])
        theta = np.array([-0.3, 0.4])
        for sample_weight in (None, np.array([0.5, 2.0, 1.5])):
            for gamma in (0.1, 3.0):
                with self.subTest(sample_weight=sample_weight, gamma=gamma):
                    kwargs = dict(sample_weight=sample_weight, gamma=gamma)
                    loss_ml = _loglike_logreg(w_ml, X, y, **kwargs)
                    loss_theta = _loglike_logreg(theta, X, y, **kwargs)
                    expected = np.exp(-loss_theta) / np.exp(-loss_ml)
                    actual = _pi_h(theta, loss_ml, X, y, **kwargs)
                    np.testing.assert_allclose(actual, expected, rtol=1e-14)

    def test_pi_h_large_losses(self):
        X = np.zeros((1200, 1))
        y = np.tile([-1, 1], 600)
        w_ml = np.zeros(2)
        probability = 0.52
        theta = np.array([0.7, np.log(probability / (1 - probability))])
        for sample_weight in (None, np.full(len(y), 2.0)):
            total_weight = (
                len(y) if sample_weight is None else sample_weight.sum()
            )
            for gamma in (0.1, 3.0):
                with self.subTest(sample_weight=sample_weight, gamma=gamma):
                    kwargs = dict(sample_weight=sample_weight, gamma=gamma)
                    loss_ml = _loglike_logreg(w_ml, X, y, **kwargs)
                    loss_theta = _loglike_logreg(theta, X, y, **kwargs)
                    self.assertEqual(np.exp(-loss_ml), 0)
                    self.assertEqual(np.exp(-loss_theta), 0)
                    # Balanced labels give this closed-form likelihood ratio.
                    expected = (4 * probability * (1 - probability)) ** (
                        total_weight / 2
                    ) * np.exp(-gamma * theta[0] ** 2 / 2)
                    with np.errstate(divide="raise", invalid="raise"):
                        self.assertEqual(
                            _pi_h(w_ml, loss_ml, X, y, **kwargs), 1
                        )
                        actual = _pi_h(theta, loss_ml, X, y, **kwargs)
                    np.testing.assert_allclose(actual, expected, rtol=1e-11)

    def test_query_logreg_large_losses(self):
        probabilities = np.linspace(0.5, 0.99, 50)
        likelihoods = (4 * probabilities * (1 - probabilities)) ** 600
        expected = np.max(np.minimum(likelihoods, 2 * probabilities - 1))
        for n_samples, sample_weight in ((1200, None), (2, [600, 600])):
            with self.subTest(n_samples=n_samples):
                with np.errstate(divide="raise", invalid="raise"):
                    indices, utilities = EpistemicUncertaintySampling(
                        random_state=0
                    ).query(
                        np.zeros((n_samples, 1)),
                        np.tile([0, 1], n_samples // 2),
                        clf=SklearnClassifier(
                            LogisticRegression(), classes=[0, 1]
                        ),
                        sample_weight=sample_weight,
                        candidates=np.array([[0.0], [1.0]]),
                        return_utilities=True,
                    )
                self.assertEqual(indices.shape, (1,))
                self.assertEqual(utilities.shape, (1, 2))
                self.assertIn(indices[0], (0, 1))
                self.assertTrue(np.isfinite(utilities).all())
                self.assertTrue(((0 <= utilities) & (utilities <= 1)).all())
                self.assertAlmostEqual(utilities[0, 0], expected, delta=1e-7)

    def test_theta(self):
        def func1(x):
            return x[0] * x[0] - x[1] * x[1]

        def func2(x):
            return -x[0] * x[0] + x[1] * x[1]

        alpha = 0.5
        x0 = np.array([1, 0])
        A = np.array([0, 1])
        self.assertTrue((_theta(func1, alpha, x0, A) == 0).all())
        self.assertTrue(np.isnan(_theta(func2, alpha, x0, A)).all())

    def test_epistemic_uncertainty_logreg(self):
        clf = SklearnClassifier(
            LogisticRegression(),
            classes=[0, 1, 2],
            random_state=42,
        ).fit(self.X, self.y)
        self.assertRaises(
            ValueError,
            _epistemic_uncertainty_logreg,
            X_cand=self.candidates,
            X=self.X,
            y=self.y,
            clf=clf,
        )

        clf = SklearnClassifier(
            DecisionTreeClassifier(),
            classes=[0, 1],
            random_state=42,
        )
        self.assertRaises(
            TypeError,
            _epistemic_uncertainty_logreg,
            X_cand=self.candidates,
            X=self.X,
            y=self.y,
            clf=clf,
        )

        self.assertRaises(
            TypeError,
            _epistemic_uncertainty_logreg,
            X_cand=self.candidates,
            X=self.X,
            y=self.y,
            clf=self.clf,
        )

        for n_negative, n_positive in ((1, 1), (2, 1), (1, 2), (4, 1), (1, 4)):
            with self.subTest(n_negative=n_negative, n_positive=n_positive):
                X = np.zeros((n_negative + n_positive, 1))
                y = np.array([-1] * n_negative + [1] * n_positive)
                clf = SklearnClassifier(
                    LogisticRegression(tol=1e-10), classes=[-1, 1]
                ).fit(X, y)
                alpha = np.linspace(0.01, 0.99, 99)
                maximum = (n_negative / len(y)) ** n_negative * (
                    n_positive / len(y)
                ) ** n_positive
                likelihood = (
                    alpha**n_positive * (1 - alpha) ** n_negative / maximum
                )
                expected = min(
                    np.max(np.minimum(likelihood, 2 * alpha - 1)),
                    np.max(np.minimum(likelihood, 1 - 2 * alpha)),
                )
                actual = _epistemic_uncertainty_logreg(
                    np.zeros((1, 1)), X, y, clf
                )
                np.testing.assert_allclose(actual, expected, atol=1e-7)

    def test_logreg_label_encoding(self):
        X = np.array([[-2.0], [-1.0], [1.0], [2.0], [0.0], [0.8]])
        sample_weight = np.array([1, 0.5, 1.5, 1, 7, 9])
        qs = EpistemicUncertaintySampling(missing_label=None, random_state=0)
        query_params = dict(
            X=X, sample_weight=sample_weight, return_utilities=True
        )
        expected_indices, expected_utilities = qs.query(
            **query_params,
            y=[-1, -1, 1, 1, None, None],
            clf=SklearnClassifier(
                LogisticRegression(tol=1e-10),
                classes=[-1, 1],
                missing_label=None,
            ),
        )
        for labels in ([0, 1], [2, 5], [5, 2], ["cat", "dog"], ["dog", "cat"]):
            y = [labels[0], labels[0], labels[1], labels[1], None, None]
            for classes in (None, labels[::-1]):
                for fit_clf in (True, False):
                    with self.subTest(
                        labels=labels, classes=classes, fit_clf=fit_clf
                    ):
                        clf = SklearnClassifier(
                            LogisticRegression(tol=1e-10),
                            classes=classes,
                            missing_label=None,
                        )
                        if not fit_clf:
                            clf.fit(X, y, sample_weight=sample_weight)
                        indices, utilities = qs.query(
                            **query_params, y=y, clf=clf, fit_clf=fit_clf
                        )
                        np.testing.assert_array_equal(
                            indices, expected_indices
                        )
                        np.testing.assert_allclose(
                            utilities, expected_utilities, atol=1e-6
                        )

    def test_query(self):
        query_params = deepcopy(self.query_default_params_clf)
        query_params["return_utilities"] = True

        # query - ParzenWindowClassifier
        clf = ParzenWindowClassifier(
            classes=self.classes, random_state=self.random_state
        )
        qs = EpistemicUncertaintySampling()
        qs.query(**self.kwargs_MISSING_LABEL, clf=clf)

        best_indices, utilities = qs.query(
            **self.kwargs, clf=clf, return_utilities=True
        )
        self.assertEqual(utilities.shape, (1, len(self.candidates)))
        self.assertEqual(best_indices.shape, (1,))

        # query - logistic regression
        clf = SklearnClassifier(
            LogisticRegression(),
            classes=self.classes,
            random_state=42,
        )

        qs = EpistemicUncertaintySampling()
        qs.query(**self.kwargs_MISSING_LABEL, clf=clf)

        best_indices, utilities = qs.query(
            **self.kwargs, clf=clf, return_utilities=True
        )
        self.assertEqual(utilities.shape, (1, len(self.candidates)))
        self.assertEqual(best_indices.shape, (1,))

        best_indices_s, utilities_s = qs.query(
            **self.kwargs,
            clf=clf,
            return_utilities=True,
            sample_weight=[0.5, 1, 1, 1],
        )
        comp = utilities_s == utilities
        self.assertTrue(not comp.all())
