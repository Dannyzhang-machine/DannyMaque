import unittest
from information import identity_value


class InformationTests(unittest.TestCase):
    def test_same_public_posterior(self):
        result = identity_value([[1, 2], [2, 4]], [[0, 1], [1, 0]])
        self.assertAlmostEqual(result["identity_nats"], 0)
        self.assertAlmostEqual(result["value_gain"], 0)

    def test_information_can_have_zero_decision_value(self):
        result = identity_value([[9, 1], [1, 9]], [[1, 0], [2, 0]])
        self.assertGreater(result["identity_nats"], 0)
        self.assertEqual(result["type_actions"], [0, 0])
        self.assertAlmostEqual(result["value_gain"], 0)

    def test_identity_changes_optimal_action(self):
        result = identity_value([[9, 1], [1, 9]], [[1, 0], [0, 1]])
        self.assertAlmostEqual(result["value_gain"], .4)
        self.assertAlmostEqual(result["tv_bound"], .4)
