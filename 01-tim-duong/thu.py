"""Thay đầu vào rồi chạy lại. Không ghi vào results/ hay dữ liệu web."""

# SỬA Ở ĐÂY. Ví dụ: "oval", "AOERC", "landmark=green_library".
XUAT_PHAT = "gates"
DICH = "landmark=rains"
DIEM_GHE = ["landmark=bookstore", "amenity=food"]  # [] nếu đi thẳng
THEO_THU_TU = False  # True: lấy các điểm ghé theo thứ tự trong danh sách
HE_SO_H = 1.0        # 0: A* dùng h = 0. Thử thêm 0.5 rồi 1.0.
GHE_IT_NHAT_MOT = False  # True: ghé nhà sách HOẶC chỗ ăn, có thể ghé cả hai.

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "route"
sys.path.insert(0, str(ROOT))
try:
    from mapUtil import createCustomMap, locationFromTag, checkValid, getTotalCost
except ModuleNotFoundError as exc:
    if exc.name != "osmium":
        raise
    raise SystemExit("Thiếu osmium. Dùng CHAY_THU.bat hoặc cài python -m pip install osmium==4.3.1")
from submission import (WaypointsShortestPathProblem, StraightLineHeuristic,
                        NoWaypointsHeuristic, aStarReduction)
from util import State, UniformCostSearch


def load_map():
    return createCustomMap(str(ROOT / "data/stanford.pbf"),
                           str(ROOT / "data/stanford-landmarks.json"))


def advance(remaining, tags):
    # Một vị trí có thể thỏa nhiều yêu cầu liên tiếp.
    while remaining and remaining[0] in tags:
        remaining = remaining[1:]
    return remaining


class OrderedRoute(WaypointsShortestPathProblem):
    """Biến thể riêng. Được đi ngang điểm ghé sau, nhưng chưa tính là đã ghé."""
    def __init__(self, start, stops, end, city):
        super().__init__(start, stops, end, city)
        self.waypointTags = tuple(stops)  # Giữ thứ tự, không sorted như bài gốc.

    def startState(self):
        tags = self.cityMap.tags[self.startLocation]
        return State(self.startLocation, advance(self.waypointTags, tags))

    def actionSuccessorsAndCosts(self, state):
        for neighbor, distance in self.cityMap.distances[state.location].items():
            remaining = advance(state.memory, self.cityMap.tags[neighbor])
            yield neighbor, State(neighbor, remaining), distance


class AnyStopRoute(WaypointsShortestPathProblem):
    def isEnd(self, state):
        # Mỗi tag đã gặp bị xóa khỏi memory, kể cả ở điểm xuất phát.
        visited = len(state.memory) < len(self.waypointTags)
        return visited and self.endTag in self.cityMap.tags[state.location]


class Scaled:
    def __init__(self, heuristic, factor):
        self.heuristic, self.factor = heuristic, factor

    def evaluate(self, state):
        return 0.0 if self.factor == 0 else self.factor * self.heuristic.evaluate(state)


def solve(city, start_tag, end, stops, ordered=False, factor=1.0, any_stop=False):
    if any_stop and (ordered or not stops):
        raise ValueError("Ghé ít nhất một điểm cần DIEM_GHE khác [] và THEO_THU_TU = False.")
    if not 0 <= factor <= 1:
        raise ValueError("Dùng 0 ≤ HE_SO_H ≤ 1 để giữ điều kiện nhất quán.")
    start = locationFromTag("landmark=" + start_tag, city)
    if start is None:
        raise ValueError(f"Không tìm thấy điểm xuất phát {start_tag!r}. Kiểm tra chữ hoa và thường.")
    for tag in [end, *stops]:
        if locationFromTag(tag, city) is None:
            raise ValueError(f"Không có tag {tag!r} trên bản đồ.")
    route = OrderedRoute if ordered else WaypointsShortestPathProblem
    if any_stop:
        route = AnyStopRoute
    problem = route(start, stops, end, city)
    results = []
    for name, cls in [("UCS", None), ("A* thẳng", StraightLineHeuristic),
                      ("A* bỏ điểm ghé khi ước lượng", NoWaypointsHeuristic)]:
        model = aStarReduction(problem, Scaled(cls(end, city), factor)) if cls else problem
        search = UniformCostSearch()
        search.solve(model)
        if search.actions is None:
            raise ValueError(f"{name} không tìm được đường.")
        path = [start] + search.actions
        assert checkValid(path, city, start, end, [] if any_stop else stops), "Đường không hợp lệ"
        if any_stop:
            assert any(tag in city.tags[p] for p in path for tag in stops), "Chưa ghé điểm nào"
        if ordered:  # Kiểm tra thứ tự độc lập với cách cập nhật trạng thái.
            pos = 0
            for tag in stops:
                while pos < len(path) and tag not in city.tags[path[pos]]:
                    pos += 1
                assert pos < len(path), "Sai thứ tự ghé"
        meters = getTotalCost(path, city)
        if results:
            assert math.isclose(meters, results[0][1], abs_tol=1e-6), "A* khác UCS"
        results.append((name, meters, search.numStatesExplored))
    return results


if __name__ == "__main__":
    print(f"{XUAT_PHAT} → {DIEM_GHE} → {DICH} | Thứ tự: {THEO_THU_TU} | Hệ số h: {HE_SO_H}")
    try:
        if GHE_IT_NHAT_MOT:
            print("Chỉ cần ghé ít nhất một điểm trong danh sách.")
        rows = solve(load_map(), XUAT_PHAT, DICH, DIEM_GHE, THEO_THU_TU, HE_SO_H, GHE_IT_NHAT_MOT)
        for name, meters, states in rows:
            print(f"{name:30} {meters:10.3f} m   {states:6} trạng thái")
        print(f"A* thứ hai giảm {(1 - rows[2][2] / rows[0][2]):.2%} số trạng thái so với UCS.")
    except ValueError as error:
        raise SystemExit(str(error))
