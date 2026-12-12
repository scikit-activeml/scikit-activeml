import unittest

import numpy as np

from skactiveml.pool._core_set import CoreSet, k_greedy_center
from skactiveml.utils import MISSING_LABEL
from skactiveml.tests.template_query_strategy import (
    TemplateSingleAnnotatorPoolQueryStrategy,
)


class TestCoreSet(TemplateSingleAnnotatorPoolQueryStrategy, unittest.TestCase):
    def setUp(self):
        query_default_params = {
            "X": np.linspace(0, 1, 20).reshape(10, 2),
            "y": np.hstack([[0, 1], np.full(8, MISSING_LABEL)]),
        }
        params_clf_multilabel = {
            "X": np.linspace(0, 1, 20).reshape(10, 2),
            "y": np.vstack(
                [
                    [0.0, 1.0],
                    [1.0, 0.0],
                    *[
                        np.full(2, MISSING_LABEL, dtype=float)
                        for _ in range(8)
                    ],
                ]
            ),
        }
        super().setUp(
            qs_class=CoreSet,
            init_default_params={},
            query_default_params_clf=query_default_params,
            query_default_params_clf_multilabel=params_clf_multilabel,
        )

    def test_init_param_metric(self):
        test_cases = [
            ("cosine", None),
            ("canberra", None),
            (lambda x, y: 0, None),
            ("hello", ValueError),
            (0, TypeError),
            (None, TypeError),
        ]
        self._test_param("init", "metric", test_cases)

    def test_init_param_metric_dict(self):
        test_cases = [
            ({}, None),
            ({"test": 0}, None),
            (None, None),
            ("Hello", TypeError),
        ]
        self._test_param("init", "metric_dict", test_cases)

    def test_query_param_candidates(self):
        super().test_query_param_candidates()

        X = np.arange(4).reshape(-1, 1)
        for target_type in ["single-output", "multi-label"]:
            for labels in [[0, 1, 0, 1], [0, np.nan, 0, 1]]:
                y = np.array(labels, dtype=float)
                if target_type == "multi-label":
                    y = np.column_stack([y, y])
                for candidates in [[0, 1], np.arange(4)]:
                    with self.subTest(
                        target_type=target_type,
                        labels=labels,
                        candidates=candidates,
                    ):
                        indices, utilities = CoreSet(
                            random_state=0, target_type=target_type
                        ).query(
                            X,
                            y,
                            candidates=candidates,
                            batch_size=len(candidates),
                            return_utilities=True,
                        )
                        np.testing.assert_array_equal(
                            np.sort(indices), candidates
                        )
                        distances = np.zeros(4)
                        if np.isnan(labels[1]):
                            distances[1] = 1
                        expected = np.full(4, np.nan)
                        expected[candidates] = distances[candidates]
                        np.testing.assert_allclose(utilities[0], expected)
                        for i, idx in enumerate(indices):
                            self.assertTrue(np.isfinite(utilities[i, idx]))
                            self.assertTrue(
                                np.isnan(utilities[i, indices[:i]]).all()
                            )
                        self.assertTrue(
                            np.isnan(
                                utilities[
                                    :, ~np.isin(np.arange(4), candidates)
                                ]
                            ).all()
                        )

    def test_query(self):
        # test case 1: with the same random state the init pick up
        # is the same
        core_set_1 = CoreSet(random_state=42)
        random_state = np.random.RandomState(42)

        X = random_state.choice(5, size=(10, 2))
        y = np.full(10, MISSING_LABEL)

        self.assertEqual(core_set_1.query(X, y), core_set_1.query(X, y))

        # test case 2: all utilities are not negative or np.nan
        y_1 = np.hstack([[0], np.full(9, MISSING_LABEL)])
        _, utilities = core_set_1.query(
            X, y_1, batch_size=2, return_utilities=True
        )
        for u in utilities:
            for i in u:
                if not np.isnan(i):
                    self.assertGreaterEqual(i, 0)
                else:
                    self.assertTrue(np.isnan(i))

        # test case 3: all samples have the same features, the utilities
        # are also the same.
        X_3 = np.ones((10, 2))
        y_3 = np.hstack([[0, 1], np.full(8, MISSING_LABEL)])

        _, utilities_3 = core_set_1.query(
            X_3, y_3, batch_size=1, return_utilities=True
        )
        for u in utilities_3:
            for i in u:
                if not np.isnan(i):
                    self.assertEqual(i, 0)
                else:
                    self.assertTrue(np.isnan(i))

        # test case 4: for candidates.ndim = 1
        candidates = np.arange(1, 5)
        _, utilities_4 = core_set_1.query(
            X, y_1, batch_size=1, candidates=candidates, return_utilities=True
        )
        for u in utilities_4:
            for idx, value in enumerate(u):
                if idx in candidates:
                    self.assertGreaterEqual(value, 0)
                else:
                    self.assertTrue(np.isnan(value))
        self.assertEqual(len(X), utilities_4.shape[1])

        # test case 5: for candidates with new samples
        X_cand = random_state.choice(5, size=(5, 2))
        _, utilities_5 = core_set_1.query(
            X, y_1, batch_size=2, candidates=X_cand, return_utilities=True
        )
        self.assertEqual(5, utilities_5.shape[1])

        # test case 6: remove already unlabeled samples `X[unlbld_indices]`
        # from `X` and add them as `candidates=X[unlbld_indices]` and check
        # whether the utilities are the same.
        core_set_6 = CoreSet(random_state=42)

        X = random_state.choice(5, size=(10, 2))
        y = np.full(10, MISSING_LABEL)
        y[:5] = 0

        query_indicies_6_1, utilities_6_1 = core_set_6.query(
            X, y, candidates=None, return_utilities=True
        )
        query_indicies_6_2, utilities_6_2 = core_set_6.query(
            X, y, candidates=[5, 6, 7, 8, 9], return_utilities=True
        )
        _, utilities_6_3 = core_set_6.query(
            X, y, candidates=X[[5, 6, 7, 8, 9]], return_utilities=True
        )

        np.testing.assert_array_equal(query_indicies_6_1, query_indicies_6_2)
        np.testing.assert_array_equal(utilities_6_1, utilities_6_2)
        np.testing.assert_array_equal(utilities_6_1[:, 5:], utilities_6_3)

        # test case 7: initial selection
        y_7 = np.full(10, MISSING_LABEL)
        _, utilities = core_set_1.query(
            X, y_7, batch_size=2, return_utilities=True
        )

    def test_query_with_only_labeled_candidate(self):
        X = np.arange(4, dtype=float).reshape(-1, 1)
        y = np.array([0.0, 1.0, 0.0, 1.0])
        indices, utilities = CoreSet(random_state=0).query(
            X, y, candidates=[3], return_utilities=True
        )
        np.testing.assert_array_equal(indices, [3])
        np.testing.assert_allclose(utilities, [[np.nan, np.nan, np.nan, 0]])

    def test_query_geometric_candidate_utilities(self):
        X = np.array([[0.0], [2.0], [5.0], [9.0], [10.0], [12.0]])
        candidates = np.array([0, 1, 4, 5])
        for observed in [True, False]:
            for multilabel in [True, False]:
                with self.subTest(observed=observed, multilabel=multilabel):
                    y = np.array([0, np.nan, 1, np.nan, 0, np.nan])
                    if not observed:
                        y[:] = np.nan
                    centers = np.flatnonzero(~np.isnan(y))
                    if multilabel:
                        y = np.column_stack((y, y))
                    strategy = CoreSet(
                        random_state=0,
                        target_type=(
                            "multi-label" if multilabel else "single-output"
                        ),
                    )
                    indices, utilities = strategy.query(
                        X,
                        y,
                        candidates=candidates,
                        batch_size=len(candidates),
                        return_utilities=True,
                    )
                    np.testing.assert_array_equal(
                        np.sort(indices), np.sort(candidates)
                    )
                    for step, index in enumerate(indices):
                        expected = np.full(len(X), np.nan)
                        if len(centers):
                            # Independent one-dimensional nearest-center norm.
                            expected[candidates] = np.min(
                                np.abs(X[candidates, 0, None] - X[centers, 0]),
                                axis=1,
                            )
                        else:
                            expected[candidates] = 0
                        expected[indices[:step]] = np.nan
                        np.testing.assert_allclose(utilities[step], expected)
                        self.assertEqual(
                            utilities[step, index], np.nanmax(expected)
                        )
                        centers = np.append(centers, index)


class TestKGreedyCenter(unittest.TestCase):
    def setUp(self):
        self.X = np.random.RandomState(42).choice(5, size=(10, 2))
        self.y = np.hstack([[0], np.full(9, MISSING_LABEL)])
        self.batch_size = (1,)
        self.random_state = None
        self.missing_label = (np.nan,)
        self.mapping = None
        self.n_new_cand = None

    def test_param_X(self):
        self.assertRaises(ValueError, k_greedy_center, X=[1], y=[np.nan])
        self.assertRaises(ValueError, k_greedy_center, X="string", y=[np.nan])

    def test_param_y(self):
        self.assertRaises(TypeError, k_greedy_center, X=[[1, 1]], y=1)

    def test_param_target_type(self):
        self.assertRaisesRegex(
            ValueError,
            "target_type",
            k_greedy_center,
            X=self.X,
            y=self.y,
            target_type="invalid",
        )

    def test_param_batch_size(self):
        self.assertRaises(
            TypeError, k_greedy_center, X=self.X, y=self.y, batch_size="string"
        )

    def test_batch_size_larger_than_candidates(self):
        X = np.arange(4).reshape(-1, 1)
        indices, utilities = k_greedy_center(
            X, [0, MISSING_LABEL, 1, 1], batch_size=3
        )
        np.testing.assert_array_equal(indices, [1])
        self.assertEqual(utilities.shape, (1, 4))

    def test_param_random_state(self):
        self.assertRaises(
            ValueError,
            k_greedy_center,
            X=self.X,
            y=self.y,
            random_state="string",
        )

    def test_param_mapping(self):
        self.assertRaises(
            ValueError, k_greedy_center, X=self.X, y=self.y, mapping="string"
        )
        X, y = np.arange(4).reshape(-1, 1), [0, 1, 0, 1]
        for mapping in [[0.5, 1], [-1, 1], [True, False], [0, 4]]:
            with self.subTest(mapping=mapping):
                self.assertRaises(
                    ValueError, k_greedy_center, X=X, y=y, mapping=mapping
                )
        for mapping in [[0, 1], [0.0, 1.0]]:
            with self.subTest(mapping=mapping):
                indices, utilities = k_greedy_center(
                    X=X, y=y, mapping=mapping, batch_size=2, random_state=0
                )
                np.testing.assert_array_equal(np.sort(indices), [0, 1])
                expected = np.full((2, 4), np.nan)
                expected[:, [0, 1]] = 0
                expected[1, indices[0]] = np.nan
                np.testing.assert_allclose(utilities, expected)

    def test_param_n_new_cand(self):
        self.assertRaises(
            TypeError, k_greedy_center, X=self.X, y=self.y, n_new_cand="string"
        )
        self.assertRaises(
            ValueError,
            k_greedy_center,
            X=self.X,
            y=self.y,
            mapping=np.arange(4),
            n_new_cand=5,
        )

    def test_parameter_metric(self):
        self.assertRaises(
            ValueError, k_greedy_center, X=self.X, y=self.y, metric="string"
        )
        query_idx_1, _ = k_greedy_center(
            X=self.X, y=self.y, random_state=0, metric=lambda x, y: 0
        )
        query_idx_2, _ = k_greedy_center(X=self.X, y=self.y, random_state=0)
        query_idx_3, _ = k_greedy_center(
            X=self.X,
            y=self.y,
            random_state=0,
            metric=lambda x, y: ((np.subtract(x, y) ** 2).sum()),
        )
        self.assertRaises(
            AssertionError,
            np.testing.assert_array_equal,
            query_idx_1,
            query_idx_2,
        )
        np.testing.assert_array_equal(query_idx_2, query_idx_3)

    def test_parameter_metric_dict(self):
        self.assertRaises(
            TypeError,
            k_greedy_center,
            X=self.X,
            y=self.y,
            metric_dict="string",
        )
        _, u_1 = k_greedy_center(
            X=self.X,
            y=self.y,
            random_state=0,
            metric="mahalanobis",
            metric_dict={"VI": np.eye(2) * 2},
        )
        _, u_2 = k_greedy_center(
            X=self.X,
            y=self.y,
            random_state=0,
            metric="mahalanobis",
            metric_dict={"VI": np.eye(2)},
        )
        self.assertRaises(
            AssertionError, np.testing.assert_array_equal, u_1, u_2
        )

    def test_k_greedy_center(self):
        random_state = np.random.RandomState(42)
        query_idx_1, _ = k_greedy_center(self.X, self.y, random_state=42)
        query_idx_2, _ = k_greedy_center(
            self.X, self.y, random_state=random_state
        )
        self.assertEqual(query_idx_1, query_idx_2)
