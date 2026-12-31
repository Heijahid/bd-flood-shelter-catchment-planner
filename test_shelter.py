"""Tests for shelter.py. Run: python3 -m pytest test_shelter.py  (or unittest)."""
import math
import unittest

from shelter import (CANDIDATE_SITES, SAMPLE_SHELTERS, SAMPLE_VILLAGES,
                     Mulberry32, Params, Shelter, Village,
                     effective_minutes, monte_carlo, plan,
                     rank_interventions, sensitivity)


class TestEffectiveMinutes(unittest.TestCase):
    def test_hand_calculation(self):
        # 3-4-5 triangle: 5 km at 3.2 km/h = 93.75 min dry;
        # depth 1.0 m, penalty 0.35/m -> x1.35 = 126.5625 min
        v = Village("V", 100, 0.0, 0.0, 1.0, 0.5)
        s = Shelter("S", 100, 3.0, 4.0, 0.9)
        self.assertAlmostEqual(effective_minutes(v, s, Params()), 126.5625, places=9)

    def test_zero_distance_zero_minutes(self):
        v = Village("V", 100, 1.0, 1.0, 2.0, 0.5)
        s = Shelter("S", 100, 1.0, 1.0, 0.9)
        self.assertEqual(effective_minutes(v, s, Params()), 0.0)


class TestAssignment(unittest.TestCase):
    def test_reserves_shelter_for_village_with_no_alternative(self):
        # Greedy nearest-first would put V1 in S1 and strand V2 (S2 is beyond
        # V2's 60 min limit). The exact optimiser must serve everyone.
        villages = [Village("V1", 100, 0.0, 0.0, 0.0, 0.0),
                    Village("V2", 100, 0.0, 2.0, 0.0, 0.0)]
        shelters = [Shelter("S1", 100, 0.0, 1.0, 0.9),
                    Shelter("S2", 100, 3.0, 0.0, 0.9)]
        r = plan(villages, shelters, Params(max_travel_min=60.0))
        self.assertEqual(r.served, 200)
        by_pair = {(a.village, a.shelter): a.people for a in r.assignments}
        self.assertEqual(by_pair[("V2", "S1")], 100)
        self.assertEqual(by_pair[("V1", "S2")], 100)

    def test_vulnerable_village_served_first_when_capacity_scarce(self):
        villages = [Village("LowVuln", 100, 0.0, 0.0, 0.0, 0.1),
                    Village("HighVuln", 100, 2.0, 0.0, 0.0, 0.9)]
        shelters = [Shelter("S", 100, 1.0, 0.0, 0.9)]  # equidistant
        r = plan(villages, shelters)
        unserved = dict((name, u) for name, u, _ in r.village_unserved)
        self.assertEqual(unserved["HighVuln"], 0)
        self.assertEqual(unserved["LowVuln"], 100)

    def test_beyond_max_travel_is_unserved(self):
        villages = [Village("Far", 500, 0.0, 0.0, 0.0, 0.5)]
        shelters = [Shelter("S", 5000, 20.0, 0.0, 0.9)]
        r = plan(villages, shelters)
        self.assertEqual(r.served, 0)
        self.assertEqual(r.unserved, 500)

    def test_capacity_never_exceeded_and_people_conserved(self):
        r = plan(SAMPLE_VILLAGES, SAMPLE_SHELTERS)
        for _name, load, cap in r.shelter_loads:
            self.assertLessEqual(load, cap)
        self.assertEqual(r.served + r.unserved, r.total_population)
        self.assertEqual(sum(a.people for a in r.assignments), r.served)

    def test_sample_is_capacity_bound(self):
        # Every shelter fills completely in the synthetic example:
        # served == total capacity 27,000 of 29,700 (90.9%).
        r = plan(SAMPLE_VILLAGES, SAMPLE_SHELTERS)
        self.assertEqual(r.total_population, 29700)
        self.assertEqual(r.served, 27000)
        self.assertAlmostEqual(r.served_pct, 90.909, places=2)
        self.assertAlmostEqual(r.mean_minutes_served, 38.2, delta=0.15)

    def test_empty_villages_rejected(self):
        with self.assertRaises(ValueError):
            plan([], SAMPLE_SHELTERS)


class TestMonteCarlo(unittest.TestCase):
    def test_rng_matches_javascript_mulberry32(self):
        rng = Mulberry32(20261231)
        self.assertAlmostEqual(rng.next(), 0.352563, places=5)
        self.assertAlmostEqual(rng.next(), 0.470390, places=5)
        self.assertAlmostEqual(rng.next(), 0.159132, places=5)

    def test_seeded_reproducible_and_bounded(self):
        a = monte_carlo(SAMPLE_VILLAGES, SAMPLE_SHELTERS, trials=200)
        b = monte_carlo(SAMPLE_VILLAGES, SAMPLE_SHELTERS, trials=200)
        self.assertEqual(a.mean_served_pct, b.mean_served_pct)
        self.assertTrue(0.0 <= a.p10_served_pct <= a.p90_served_pct <= 100.0)
        # uncertainty can only hurt vs the deterministic 90.9% here
        self.assertLess(a.mean_served_pct, 90.91)

    def test_perfect_shelters_near_deterministic(self):
        shelters = [Shelter(s.name, s.capacity, s.x_km, s.y_km, 1.0)
                    for s in SAMPLE_SHELTERS]
        mc = monte_carlo(SAMPLE_VILLAGES, shelters, trials=100)
        self.assertGreater(mc.mean_served_pct, 80.0)


class TestInterventionsAndSensitivity(unittest.TestCase):
    def test_ranking_sorted_and_gains_bounded(self):
        ranked = rank_interventions(SAMPLE_VILLAGES, SAMPLE_SHELTERS)
        per_lakh = [iv.gain_per_lakh for iv in ranked]
        self.assertEqual(per_lakh, sorted(per_lakh, reverse=True))
        for iv in ranked:
            self.assertGreaterEqual(iv.served_gain, 0)
            self.assertLessEqual(iv.served_gain, 2700)  # cannot beat unserved
        # repairing the worst shelter beats building new, per lakh
        self.assertIn("Repair Shelter E", ranked[0].name)
        build = [iv for iv in ranked if iv.name.startswith("Build")]
        self.assertEqual(len(build), len(CANDIDATE_SITES))

    def test_faster_walking_never_serves_fewer(self):
        rows = dict(sensitivity(SAMPLE_VILLAGES, SAMPLE_SHELTERS))
        self.assertGreaterEqual(rows["Walking speed +20%"],
                                rows["Walking speed -20%"])
        self.assertGreaterEqual(rows["Max travel 90 min"],
                                rows["Max travel 60 min"])


if __name__ == "__main__":
    unittest.main()
