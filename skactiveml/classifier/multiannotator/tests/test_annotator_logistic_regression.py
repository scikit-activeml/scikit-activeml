import unittest
import numpy as np

from itertools import combinations
from sklearn.utils.validation import check_is_fitted
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression

from skactiveml.tests.template_estimator import (
    TemplateEstimator,
    TemplateMultiAnnotatorClassifier,
)
from skactiveml.classifier.multiannotator import AnnotatorLogisticRegression


class TestAnnotatorLogisticRegression(
    TemplateMultiAnnotatorClassifier, TemplateEstimator, unittest.TestCase
):
    def setUp(self):
        self.X = np.zeros((2, 1))
        self.y_nan = [["nan", "nan", "nan"], ["nan", "nan", "nan"]]
        self.y = np.array([["tokyo", "nan", "paris"], ["tokyo", "nan", "nan"]])
        self.w = np.array([[2, np.nan, 1], [1, 1, 1]])
        self.classes = ["tokyo", "paris"]
        self.n_classes = len(self.classes)
        init_default_params = {
            "n_annotators": self.y.shape[-1],
            "classes": self.classes,
            "cost_matrix": None,
            "missing_label": "nan",
            "random_state": 0,
        }

        # Define default parameters for fitting.
        fit_default_params = {
            "X": self.X,
            "y": self.y,
        }

        # Define default parameters for predicting.
        predict_default_params = {"X": self.X}

        super().setUp(
            estimator_class=AnnotatorLogisticRegression,
            init_default_params=init_default_params,
            fit_default_params=fit_default_params,
            predict_default_params=predict_default_params,
        )
        self.target_contract_estimator_factory = lambda: (
            AnnotatorLogisticRegression(
                classes=self.classes,
                missing_label="nan",
                random_state=0,
            )
        )
        self.target_contract_fit_params = fit_default_params

    def test_init_param_n_annotators(self):
        lr = AnnotatorLogisticRegression()
        self.assertEqual(lr.n_annotators, None)
        lr = AnnotatorLogisticRegression(n_annotators=3)
        self.assertEqual(lr.n_annotators, 3)
        lr = AnnotatorLogisticRegression(n_annotators=3.5, missing_label="nan")
        self.assertRaises(TypeError, lr.fit, X=self.X, y=self.y)
        lr = AnnotatorLogisticRegression(n_annotators=0, missing_label="nan")
        self.assertRaises(ValueError, lr.fit, X=self.X, y=self.y)
        lr = AnnotatorLogisticRegression(n_annotators=1, missing_label="nan")
        self.assertRaises(ValueError, lr.fit, X=self.X, y=self.y)

    def test_init_param_tol(self):
        lr = AnnotatorLogisticRegression()
        self.assertEqual(lr.tol, 1.0e-4)
        lr = AnnotatorLogisticRegression(tol=1.0e-10)
        self.assertEqual(lr.tol, 1.0e-10)
        lr = AnnotatorLogisticRegression(tol=[0.1], missing_label="nan")
        self.assertRaises(TypeError, lr.fit, X=self.X, y=self.y)
        lr = AnnotatorLogisticRegression(tol=0.0, missing_label="nan")
        self.assertRaises(ValueError, lr.fit, X=self.X, y=self.y)

    def test_init_param_solver(self):
        lr = AnnotatorLogisticRegression()
        self.assertEqual(lr.solver, "Newton-CG")
        lr = AnnotatorLogisticRegression(solver="CG")
        self.assertEqual(lr.solver, "CG")
        lr = AnnotatorLogisticRegression(missing_label="nan", solver="Test")
        self.assertRaises(ValueError, lr.fit, X=self.X, y=self.y)

    def test_init_param_solver_dict(self):
        lr = AnnotatorLogisticRegression()
        self.assertEqual(lr.solver_dict, None)
        lr = AnnotatorLogisticRegression(solver_dict={"verbose": 0})
        self.assertTrue(isinstance(lr.solver_dict, dict))
        lr = AnnotatorLogisticRegression(
            missing_label="nan", solver_dict="Test"
        )
        self.assertRaises(TypeError, lr.fit, X=self.X, y=self.y)

    def test_init_param_fit_intercept(self):
        lr = AnnotatorLogisticRegression()
        self.assertTrue(lr.fit_intercept)
        lr = AnnotatorLogisticRegression(fit_intercept=False)
        self.assertFalse(lr.fit_intercept)
        lr = AnnotatorLogisticRegression(
            missing_label="nan", fit_intercept="Test"
        )
        self.assertRaises(TypeError, lr.fit, X=self.X, y=self.y)

    def test_init_param_max_iter(self):
        lr = AnnotatorLogisticRegression()
        self.assertEqual(lr.max_iter, 100)
        lr = AnnotatorLogisticRegression(max_iter=10)
        self.assertEqual(lr.max_iter, 10)
        lr = AnnotatorLogisticRegression(max_iter=[1], missing_label="nan")
        self.assertRaises(TypeError, lr.fit, X=self.X, y=self.y)
        lr = AnnotatorLogisticRegression(max_iter=0, missing_label="nan")
        self.assertRaises(ValueError, lr.fit, X=self.X, y=self.y)

    def test_init_param_annot_prior_full(self):
        lr = AnnotatorLogisticRegression()
        self.assertEqual(lr.annot_prior_full, 1)
        lr = AnnotatorLogisticRegression(annot_prior_full=2)
        self.assertEqual(lr.annot_prior_full, 2)
        self._test_param(
            "init",
            "annot_prior_full",
            [(0, ValueError), ([1, 1], ValueError)],
        )
        for value in (np.nan, np.inf, -np.inf):
            self._test_param(
                "init",
                "annot_prior_full",
                [(value, ValueError), ([1, 1, value], ValueError)],
                replace_fit_params={"y": self.y_nan},
            )
        for X, y in (
            (self.X, self.y_nan),
            (self.X, self.y),
            (self.X[:0], self.y[:0]),
        ):
            self._test_param(
                "init",
                "annot_prior_full",
                [(0.5, ValueError), ([1, 1, 0.5], ValueError)],
                replace_init_params={"annot_prior_diag": 2},
                replace_fit_params={"X": X, "y": y},
            )

    def test_init_param_annot_prior_diag(self):
        lr = AnnotatorLogisticRegression()
        self.assertEqual(lr.annot_prior_diag, 0)
        lr = AnnotatorLogisticRegression(annot_prior_diag=2)
        self.assertEqual(lr.annot_prior_diag, 2)
        self._test_param(
            "init",
            "annot_prior_diag",
            [(-0.1, ValueError), ([0, 0, -0.1], ValueError)],
        )
        for value in (np.nan, np.inf, -np.inf):
            self._test_param(
                "init",
                "annot_prior_diag",
                [(value, ValueError), ([0, 0, value], ValueError)],
                replace_fit_params={"y": self.y_nan},
            )

    def test_init_param_weights_prior(self):
        lr = AnnotatorLogisticRegression()
        self.assertEqual(lr.weights_prior, 1)
        lr = AnnotatorLogisticRegression(weights_prior=0)
        self.assertEqual(lr.weights_prior, 0)
        self._test_param(
            "init",
            "weights_prior",
            [([0, 1], TypeError), (-0.1, ValueError)],
        )
        self._test_param(
            "init",
            "weights_prior",
            [(value, ValueError) for value in (np.nan, np.inf, -np.inf)],
            replace_fit_params={"y": self.y_nan},
        )

    def test_init_param_cost_matrix(self):
        test_cases = [
            (1 - np.eye(self.n_classes), None),
            (1 - np.eye(self.n_classes + 1), ValueError),
            ("test", ValueError),
            (None, None),
        ]
        self._test_param(
            "init",
            "cost_matrix",
            test_cases,
            replace_init_params={"classes": ["paris", "tokyo"]},
        )

    def test_init_param_classes(self):
        test_cases = [
            (None, None),
            (self.classes, None),
            (np.arange(1, self.n_classes + 1), TypeError),
            ("abc", TypeError),
        ]
        self._test_param("init", "classes", test_cases)

    def test_probability_outputs_with_supported_priors(self):
        X = np.array([[-1.0], [0.0], [1.0], [2.0]])
        y_sparse = np.array(
            [[0.0, np.nan], [1.0, 1.0], [np.nan, 2.0], [np.nan, np.nan]]
        )
        for full, diag in ((1, 0), (1, 2), (2.5, 0.5), ([1, 2.5], [0, 2])):
            for y in (np.full_like(y_sparse, np.nan), y_sparse, y_sparse[:0]):
                with self.subTest(full=full, diag=diag, y=y):
                    clf = AnnotatorLogisticRegression(
                        classes=[0, 1, 2],
                        n_annotators=2,
                        annot_prior_full=full,
                        annot_prior_diag=diag,
                        max_iter=3,
                        random_state=0,
                    ).fit(X[: len(y)], y)
                    self._assert_valid_probability_outputs(clf, X)

    def test_zero_weight_rows_match_removed_rows(self):
        X = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
        y = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, np.nan],
                [1.0, 1.0],
                [np.nan, np.nan],
            ]
        )
        weights = np.array(
            [[1.0, 2.0], [0.0, 0.0], [0.0, 100.0], [3.0, 1.0], [7.0, np.nan]]
        )
        keep = [0, 3]
        for max_iter in (1, 4):
            with self.subTest(max_iter=max_iter):
                params = dict(
                    classes=[0, 1], max_iter=max_iter, random_state=0
                )
                with np.errstate(divide="raise", invalid="raise"):
                    clf = AnnotatorLogisticRegression(**params).fit(
                        X, y, sample_weight=weights
                    )
                reference = AnnotatorLogisticRegression(**params).fit(
                    X[keep], y[keep], sample_weight=weights[keep]
                )
                np.testing.assert_allclose(clf.W_, reference.W_)
                np.testing.assert_allclose(clf.Alpha_, reference.Alpha_)
                np.testing.assert_allclose(
                    clf.predict_proba(X), reference.predict_proba(X)
                )
                self._assert_valid_probability_outputs(clf, X)

    def test_zero_weight_annotations_match_missing_labels(self):
        X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        y = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        weights = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [1.0, 4.0]])
        params = dict(classes=[0, 1], max_iter=4, random_state=0)
        clf = AnnotatorLogisticRegression(**params).fit(
            X, y, sample_weight=weights
        )
        reference = AnnotatorLogisticRegression(**params).fit(
            X, np.where(weights == 0, np.nan, y), sample_weight=weights
        )
        np.testing.assert_allclose(clf.W_, reference.W_)
        np.testing.assert_allclose(clf.Alpha_, reference.Alpha_)
        np.testing.assert_allclose(
            clf.predict_proba(X), reference.predict_proba(X)
        )
        self._assert_valid_probability_outputs(clf, X)

    def test_all_zero_weights_match_unlabeled_fallback(self):
        X = np.array([[-1.0], [0.0], [1.0]])
        y = np.array([[0.0, np.nan], [1.0, 0.0], [np.nan, 1.0]])
        for full, diag in ((1, 0), (2, 3)):
            with self.subTest(full=full, diag=diag):
                params = dict(
                    classes=[0, 1],
                    annot_prior_full=full,
                    annot_prior_diag=diag,
                    max_iter=3,
                    random_state=0,
                )
                with np.errstate(divide="raise", invalid="raise"):
                    clf = AnnotatorLogisticRegression(**params).fit(
                        X, y, sample_weight=np.zeros_like(y)
                    )
                reference = AnnotatorLogisticRegression(**params).fit(
                    X, np.full_like(y, np.nan)
                )
                np.testing.assert_array_equal(clf.W_, reference.W_)
                np.testing.assert_allclose(clf.Alpha_, reference.Alpha_)
                np.testing.assert_allclose(clf.predict_proba(X), 0.5)
                self._assert_valid_probability_outputs(clf, X)

    def _assert_valid_probability_outputs(self, clf, X):
        probas, performance, annotator_probas, logits = clf.predict_proba(
            X, extra_outputs=["annotator_perf", "annotator_class", "logits"]
        )
        for values in (clf.Alpha_, probas, performance, annotator_probas):
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue((values >= 0).all())
            self.assertTrue((values <= 1).all())
        for values in (clf.Alpha_, probas, annotator_probas):
            np.testing.assert_allclose(values.sum(axis=-1), 1.0)
        self.assertTrue(np.isfinite(logits).all())

    def test_sample_weights_follow_observed_rows(self):
        X = np.array([[-2.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [2.0, 1.0]])
        y = np.array([[0.0, 1.0], [np.nan, np.nan], [1.0, 1.0], [1.0, np.nan]])
        observed = np.array([True, False, True, True])
        params = {"classes": [0, 1], "random_state": 0, "max_iter": 3}
        unweighted = AnnotatorLogisticRegression(**params).fit(X, y)
        for weights in [
            np.ones_like(y),
            np.array([[8.0, 1.0], [100.0, 200.0], [1.0, 4.0], [2.0, 9.0]]),
        ]:
            with self.subTest(weights=weights):
                fitted = AnnotatorLogisticRegression(**params).fit(
                    X, y, sample_weight=weights
                )
                expected = AnnotatorLogisticRegression(**params).fit(
                    X[observed], y[observed], sample_weight=weights[observed]
                )
                np.testing.assert_allclose(
                    fitted.predict_proba(X), expected.predict_proba(X)
                )
                np.testing.assert_allclose(fitted.Alpha_, expected.Alpha_)
                if np.all(weights == 1):
                    np.testing.assert_allclose(
                        fitted.predict_proba(X), unweighted.predict_proba(X)
                    )
                else:
                    self.assertFalse(
                        np.allclose(
                            fitted.predict_proba(X),
                            unweighted.predict_proba(X),
                        )
                    )
        empty = AnnotatorLogisticRegression(**params).fit(
            X, np.full_like(y, np.nan), sample_weight=np.ones_like(y)
        )
        np.testing.assert_allclose(empty.predict_proba(X), 0.5)

    def test_fit(self):
        # ---------------------Check trivial use cases.------------------------
        lr = AnnotatorLogisticRegression(
            random_state=0,
            missing_label="nan",
            classes=["tokyo", "paris"],
            solver="Nelder-Mead",
        )
        lr.fit(X=self.X, y=self.y_nan)
        check_is_fitted(lr)
        Alpha_exp = np.ones_like(lr.Alpha_) * 0.5
        W_exp = np.zeros_like(lr.W_)
        np.testing.assert_array_equal(lr.Alpha_, Alpha_exp)
        np.testing.assert_array_equal(lr.W_, W_exp)
        lr.fit(X=self.X, y=self.y, sample_weight=self.w)
        self.assertTrue(np.abs(lr.Alpha_ - Alpha_exp).sum() > 0)
        self.assertTrue(np.abs(lr.W_ - W_exp).sum() > 0)
        self.assertRaises(ValueError, lr.fit, X=self.X, y=self.y[:, 0])
        self.assertRaises(ValueError, lr.fit, X=[], y=[])
        lr.n_annotators = 5
        lr.fit(X=[], y=[])
        y_proba, y_annot_perf, y_annot_class, y_logits = lr.predict_proba(
            X=self.X,
            extra_outputs=["annotator_perf", "annotator_class", "logits"],
        )
        y_proba_exp = np.full((len(self.X), 2), fill_value=0.5)
        np.testing.assert_array_equal(y_proba, y_proba_exp)
        y_annot_perf_exp = np.full((len(self.X), 5), fill_value=0.5)
        np.testing.assert_array_equal(y_annot_perf, y_annot_perf_exp)
        self.assertTrue((y_annot_perf <= 1).all())
        self.assertTrue((y_annot_perf >= 0).all())
        y_logits_exp = np.zeros_like(y_proba_exp)
        np.testing.assert_array_equal(y_logits, y_logits_exp)
        y_annot_class_exp = np.full((len(self.X), 5, 2), fill_value=0.5)
        np.testing.assert_array_equal(y_annot_class, y_annot_class_exp)

        # ---------------------Check advanced use cases.-----------------------
        X, y_true = make_blobs(n_samples=200, centers=5, random_state=0)
        classes = np.unique(y_true)
        y_noisy = np.column_stack(
            (y_true, y_true, y_true, (y_true + 1) % 5, np.ones_like(y_true))
        )
        y = np.full(shape=y_noisy.shape, fill_value=-1)

        # Check when there are no labels.
        lr = AnnotatorLogisticRegression(
            missing_label=-1, classes=classes, random_state=0
        )
        lr.fit(X, y)
        probas = lr.predict_proba(X)
        probas_exp = np.full((len(X), len(classes)), 1 / len(classes))
        np.testing.assert_array_equal(probas, probas_exp)
        Alpha_exp = np.full(
            (y.shape[1], len(classes), len(classes)), 1 / len(classes)
        )
        np.testing.assert_array_equal(lr.Alpha_, Alpha_exp)

        # Check training with all labels.
        lr = AnnotatorLogisticRegression(
            missing_label=-1, classes=classes, random_state=0
        )
        lr.fit(X, y_noisy)
        self.assertGreater(lr.score(X, y_true), 0.9)
        Alpha_exp = np.stack([np.eye(len(classes)) for _ in range(y.shape[1])])
        Alpha_exp[-2] = np.array(
            [
                [0, 1, 0, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 0, 1],
                [1, 0, 0, 0, 0],
            ]
        )
        Alpha_exp[-1] = np.array(
            [
                [0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0],
            ]
        )
        np.testing.assert_array_equal(lr.Alpha_, Alpha_exp)

        # Check effect of prior.
        lr = AnnotatorLogisticRegression(
            missing_label=-1,
            classes=classes,
            random_state=0,
            annot_prior_diag=[0, 0, 0, 0, 10e5],
        )
        lr.fit(X, y)
        Alpha_exp = np.full(
            (y.shape[-1], len(classes), len(classes)), 1 / len(classes)
        )
        Alpha_exp[-1] = np.eye(len(classes))
        np.testing.assert_array_equal(lr.Alpha_, Alpha_exp)
        lr.n_annotators = y.shape[-1]
        lr.fit(X=[], y=[])
        np.testing.assert_array_equal(lr.Alpha_, Alpha_exp)
        y_proba = lr.predict_proba(X=self.X)
        y_proba_exp = np.full((len(self.X), len(classes)), 1 / len(classes))
        np.testing.assert_array_equal(y_proba, y_proba_exp)
        lr.fit(X, y_noisy)
        y_pred = lr.predict(X)
        y_pred_exp = y_noisy[:, -1]
        np.testing.assert_array_equal(y_pred, y_pred_exp)
        np.testing.assert_array_equal(lr.Alpha_, Alpha_exp)
        lr = AnnotatorLogisticRegression(
            missing_label=-1,
            classes=classes,
            random_state=0,
            annot_prior_full=[2, 2, 2, 2, 2],
            annot_prior_diag=[3, 3, 3, 3, 3],
        )
        lr.fit(X, y)
        Alpha_exp = np.full((y.shape[-1], len(classes), len(classes)), 0.125)
        Alpha_exp[:, np.arange(len(classes)), np.arange(len(classes))] = 0.5
        np.testing.assert_array_equal(lr.Alpha_, Alpha_exp)

        # Check training with only labels from one annotator.
        lr = AnnotatorLogisticRegression(
            missing_label=-1,
            classes=classes,
            random_state=0,
        )
        y_1 = y.copy()
        y_1[:, 0] = y_noisy[:, 0]
        lr.fit(X, y_1)
        self.assertGreater(lr.score(X, y_1[:, 0]), 0.9)
        Alpha_exp = np.full(
            (y.shape[1], len(classes), len(classes)), 1 / len(classes)
        )
        Alpha_exp[0] = np.eye(len(classes))
        np.testing.assert_array_equal(Alpha_exp, lr.Alpha_)

        # Check training with a subset of completely unlabeled samples.
        lr = AnnotatorLogisticRegression(
            missing_label=-1,
            classes=classes,
            random_state=0,
        )
        y_2 = y.copy()
        y_2[:50] = y_noisy[:50]
        lr.fit(X, y_2)
        self.assertGreater(lr.score(X, y_true), 0.9)

        # Check training with mixes of labeled and unlabeled samples.
        y_3 = y_noisy.copy()
        mask = np.random.RandomState(0).rand(y_3.shape[0], y_3.shape[1]) < 0.5
        y_3[mask] = -1
        lr.fit(X, y_3)
        self.assertGreater(lr.score(X, y_true), 0.9)

        # Check consistency of fitting with and without bias.
        for fit_intercept in [True, False]:
            lr_sklearn = LogisticRegression(
                solver="newton-cg", random_state=0, fit_intercept=fit_intercept
            )
            lr = AnnotatorLogisticRegression(
                missing_label=-1,
                classes=classes,
                random_state=0,
                fit_intercept=fit_intercept,
            )
            y_sklearn = lr_sklearn.fit(X, y_true).predict(X)
            y_skactiveml = lr.fit(X, y_noisy).predict(X)
            np.testing.assert_array_equal(y_sklearn, y_skactiveml)

    def test_fit_param_sample_weight(self):
        test_cases = [
            (None, None),
            (np.nan, ValueError),
            (1, ValueError),
            (np.arange(len(self.fit_default_params["y"])), ValueError),
            (np.ones(self.fit_default_params["y"].shape), None),
        ]
        self._test_param(
            "fit",
            "sample_weight",
            test_cases,
        )

    def test_predict_proba(self):
        lr = AnnotatorLogisticRegression(
            random_state=0, missing_label="nan", classes=["tokyo", "paris"]
        )
        lr.fit(X=self.X, y=self.y_nan)
        P = lr.predict_proba(X=self.X)
        np.testing.assert_array_equal(P, np.ones_like(P) * 0.5)
        lr.fit(X=self.X, y=self.y, sample_weight=self.w)
        P = lr.predict_proba(X=self.X)
        np.testing.assert_array_equal(np.sum(P, axis=1), np.ones(len(P)))

    def test_predict(self):
        lr = AnnotatorLogisticRegression(
            random_state=0, missing_label="nan", classes=["tokyo", "paris"]
        )
        lr.fit(X=self.X, y=self.y_nan)
        y_pred = lr.predict(X=self.X)
        np.testing.assert_array_equal(y_pred, ["tokyo", "paris"])
        lr.fit(X=self.X, y=self.y, sample_weight=self.w)
        y_pred = lr.predict(X=self.X)
        np.testing.assert_array_equal(y_pred, ["tokyo", "tokyo"])

    def test_predict_param_extra_outputs(self):
        self._test_extra_outputs("predict")

    def test_predict_proba_param_extra_outputs(self):
        self._test_extra_outputs("predict_proba")

    def _test_extra_outputs(self, predict_method):
        test_cases = [
            ("proba", ValueError),
            (["proba"], ValueError),
            (["logits", "logits"], ValueError),
            (False, TypeError),
            (None, None),
            ([], None),
        ]
        items = [
            "logits",
            "annotator_perf",
            "annotator_class",
        ]

        all_combinations = [
            list(combo)
            for r in range(1, len(items) + 1)
            for combo in combinations(items, r)
        ]
        for comb in all_combinations:
            test_cases.append((comb, None))
        self._test_param(
            predict_method,
            "extra_outputs",
            test_cases,
            extras_params={"X": self.X},
        )
