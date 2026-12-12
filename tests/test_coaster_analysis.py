import unittest

import numpy as np
import pandas as pd

from coaster_analysis import analyze


class CoasterAuditTests(unittest.TestCase):
    def test_duplicate_and_pairwise_policy(self):
        a = ("Alpha", "P1", "2000-01-01", "Wood", "Maker", "Open", 10, 20, 0, None)
        b = ("Beta", "P1", "2000-01-01", "Wood", "Maker", "Open", 20, 40, 1, 3)
        c = ("Gamma", "P2", "2001-01-01", "Steel", "Maker", "Open", 30, 60, 2, 4)
        d = ("Alpha", "P1", "2000-01-01", "Wood", "Maker", "Closed", 20, -1, 0, 2)
        e = ("Alpha", "P2", "2002-01-01", "Steel", "Maker", "Open", np.inf, 50, 1, 4)
        cols = ("coaster_name", "Location", "opening_date_clean", "Type_Main",
                "Manufacturer", "Status", "speed_mph", "height_ft", "Inversions_clean", "Gforce_clean")
        rows = pd.DataFrame((a, a, b, c, d, e), columns=cols)
        rows["height_value"] = [20, 20, 12.192, 60, -1, 50]
        rows["height_unit"] = ["ft", "ft", "m", "ft", "ft", "ft"]
        rows.loc[0:1, "height_ft"] = np.nan
        clean, corr, n, results = analyze(rows)
        self.assertEqual(len(clean), 5)
        self.assertEqual(results["exact_duplicate_rows_removed"], 1)
        self.assertEqual(results["rows_flagged_for_shared_complete_ride_key"], 2)
        self.assertEqual(n.loc["height_ft", "speed_mph"], 3)
        self.assertAlmostEqual(clean.loc[1, "height_ft"], 40)
        self.assertEqual(results["supplied_positive_height_coverage"], 3)
        self.assertEqual(results["normalized_positive_height_coverage"], 4)
        self.assertAlmostEqual(corr.loc["height_ft", "speed_mph"], 1)
        self.assertEqual(results["height_speed"]["spearman_rho"], 1)
        self.assertTrue(pd.isna(clean.loc[3, "height_ft"]))
        self.assertTrue(pd.isna(clean.loc[4, "speed_mph"]))

    def test_schema_is_validated(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            analyze(pd.DataFrame())
