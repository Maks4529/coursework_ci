import unittest
from src.objective import rastrigin, clip_vector, LOW, HIGH, DIM
from src.genetic_algorithm import run_ga
from src.random_search import run_random_search


class TestOptimizationSuite(unittest.TestCase):
    def test_rastrigin_known_points(self):
        # Глобальний мінімум в (0, 0) дорівнює 0
        self.assertAlmostEqual(rastrigin([0.0, 0.0]), 0.0, places=10)
        # Контрольні точки з прикладу методичних вказівок
        self.assertAlmostEqual(rastrigin([1.0, -1.0]), 2.0, places=10)
        self.assertAlmostEqual(rastrigin([-1.0, 3.0]), 10.0, places=10)

    def test_bounds_clipping(self):
        clipped = clip_vector([-10.5, 7.2])
        self.assertEqual(clipped, [LOW, HIGH])
        self.assertEqual(len(clipped), DIM)

    def test_reproducibility_by_seed(self):
        res1 = run_ga(rastrigin, clip_vector, DIM, LOW, HIGH, seed=42)
        res2 = run_ga(rastrigin, clip_vector, DIM, LOW, HIGH, seed=42)
        self.assertEqual(res1.best_x, res2.best_x)
        self.assertEqual(res1.best_f, res2.best_f)

    def test_budget_and_bounds_compliance(self):
        ga_res = run_ga(
            rastrigin, clip_vector, DIM, LOW, HIGH, seed=101, pop_size=40, generations=75
        )
        self.assertEqual(ga_res.evaluations, 3040)
        self.assertEqual(len(ga_res.history), 76)
        for coord in ga_res.best_x:
            self.assertTrue(LOW <= coord <= HIGH)

        rs_res = run_random_search(rastrigin, DIM, LOW, HIGH, seed=101, budget=3040)
        self.assertEqual(rs_res.evaluations, 3040)
        self.assertEqual(len(rs_res.history), 76)


if __name__ == "__main__":
    unittest.main()