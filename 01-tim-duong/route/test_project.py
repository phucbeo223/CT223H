"""Additional edge cases with manually known optimal distances."""
import unittest
from mapUtil import CityMap, GeoLocation, getTotalCost, checkValid
from submission import WaypointsShortestPathProblem, NoWaypointsHeuristic, aStarReduction
from util import UniformCostSearch


class RouteEdgeCases(unittest.TestCase):
    def solve_case(self, tags, edges, waypoints, end, expected):
        city = CityMap()
        for name, values in tags.items():
            city.addLocation(name, GeoLocation(0, 0), values)
        for source, target, cost in edges:
            city.addConnection(source, target, cost)
        problem = WaypointsShortestPathProblem('S', waypoints, end, city)
        for astar in [False, True]:
            with self.subTest(astar=astar):
                model = aStarReduction(problem, NoWaypointsHeuristic(end, city)) if astar else problem
                search = UniformCostSearch()
                search.solve(model)
                if expected is None:
                    self.assertIsNone(search.pathCost)
                else:
                    self.assertIsNotNone(search.pathCost)
                    path = ['S'] + search.actions
                    self.assertTrue(checkValid(path, city, 'S', end, waypoints))
                    self.assertAlmostEqual(getTotalCost(path, city), expected)

    def test_start_already_satisfies_all(self):
        self.solve_case({'S': ['food', 'shop', 'goal']}, [], ['food', 'shop'], 'goal', 0)

    def test_one_stop_covers_two_tags_and_requires_return(self):
        self.solve_case({'S': ['goal'], 'A': ['food', 'shop']},
                        [('S', 'A', 2)], ['food', 'shop'], 'goal', 4)

    def test_disconnected_goal(self):
        self.solve_case({'S': [], 'A': [], 'G': ['goal']},
                        [('S', 'A', 1)], [], 'goal', None)

    def test_missing_goal_tag(self):
        self.solve_case({'S': [], 'A': []}, [('S', 'A', 1)], [], 'goal', None)

    def test_unreachable_waypoint(self):
        self.solve_case({'S': [], 'G': ['goal'], 'W': ['food']},
                        [('S', 'G', 1)], ['food'], 'goal', None)

    def test_multiple_goals_choose_cheaper_path(self):
        self.solve_case({'S': [], 'A': ['goal'], 'B': ['goal']},
                        [('S', 'A', 10), ('S', 'B', 2)], [], 'goal', 2)


if __name__ == '__main__':
    unittest.main()
