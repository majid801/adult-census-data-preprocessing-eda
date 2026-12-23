import unittest
import pandas as pd
from src.cleaning import remove_duplicates, add_features, clip_outliers_iqr

class TestCleaningHelpers(unittest.TestCase):
    def test_remove_duplicates(self):
        frame = pd.DataFrame({"age": [20, 20, 30]})
        result, removed = remove_duplicates(frame)
        self.assertEqual(removed, 1)
        self.assertEqual(len(result), 2)

    def test_add_features(self):
        frame = pd.DataFrame({
            "age": [24, 40], "capital_gain": [100, 0], "capital_loss": [0, 50]
        })
        result = add_features(frame)
        self.assertEqual(result.loc[0, "capital_net"], 100)
        self.assertEqual(result.loc[1, "has_capital_activity"], 1)
        self.assertIn("age_group", result.columns)

    def test_iqr_clipping(self):
        train = pd.DataFrame({"age": [20, 21, 22, 23, 24, 200]})
        test = pd.DataFrame({"age": [19, 250]})
        train_out, test_out, limits = clip_outliers_iqr(train, test, ["age"])
        self.assertLessEqual(train_out["age"].max(), limits["age"]["upper"])
        self.assertLessEqual(test_out["age"].max(), limits["age"]["upper"])

if __name__ == "__main__":
    unittest.main()
