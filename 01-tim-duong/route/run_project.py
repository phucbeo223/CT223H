"""Reproducible Stanford demos: run with .venv/Scripts/python.exe run_project.py."""
import argparse
import csv
import json
import math
import platform
import statistics
from pathlib import Path
from time import perf_counter
from importlib.metadata import version

from mapUtil import createStanfordMap, locationFromTag, checkValid, getTotalCost
from submission import (WaypointsShortestPathProblem, StraightLineHeuristic,
                        NoWaypointsHeuristic, aStarReduction)
from util import UniformCostSearch

ROOT = Path(__file__).resolve().parent


def export_map(city, path, tags, title, destination):
    # Cartesian lon/lat view avoids external map-tile and topology downloads.
    import plotly.graph_objects as go
    xs, ys = [], []
    for source, neighbors in city.distances.items():
        for target in neighbors:
            if source < target:
                a, b = city.geoLocations[source], city.geoLocations[target]
                xs.extend([a.longitude, b.longitude, None])
                ys.extend([a.latitude, b.latitude, None])
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode='lines',
                    line=dict(color='#cbd5e1', width=1), hoverinfo='skip', name='Roads'))
    fig.add_trace(go.Scatter(x=[city.geoLocations[p].longitude for p in path],
                  y=[city.geoLocations[p].latitude for p in path], mode='lines',
                  line=dict(color='#2563eb', width=4), name='Route'))
    markers = [(path[0], 'Start', '#dc2626'), (path[-1], 'Goal', '#16a34a')]
    for tag in tags:
        markers.append((next(p for p in path if tag in city.tags[p]), tag, '#f59e0b'))
    for location, label, color in markers:
        geo = city.geoLocations[location]
        fig.add_trace(go.Scatter(x=[geo.longitude], y=[geo.latitude], mode='markers',
                      marker=dict(size=13, color=color), name=label,
                      text=['; '.join(city.tags[location])], hoverinfo='text'))
    fig.update_layout(title=title, template='plotly_white', xaxis_title='Longitude',
                      yaxis_title='Latitude', legend=dict(orientation='h', y=-0.15))
    fig.update_yaxes(scaleanchor='x', scaleratio=1 / math.cos(math.radians(37.43)))
    fig.write_html(destination, include_plotlyjs=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    import os
    os.chdir(ROOT)
    output = ROOT / 'results'
    output.mkdir(exist_ok=True)
    city = createStanfordMap()
    scenarios = [
        ('nearest_food', 'gates', [], 'amenity=food'),
        ('home_via_stops', 'gates', ['landmark=bookstore', 'amenity=food'], 'landmark=rains'),
        ('library_via_stops', 'AOERC', ['amenity=food', 'landmark=bookstore'], 'landmark=green_library'),
    ]
    rows, runs = [], []
    for name, start_tag, waypoints, end in scenarios:
        start = locationFromTag('landmark=' + start_tag, city)
        problem = WaypointsShortestPathProblem(start, waypoints, end, city)
        reference_cost = None
        for algorithm, heuristic_type in [('UCS', None), ('Astar_straight', StraightLineHeuristic),
                                           ('Astar_no_waypoints', NoWaypointsHeuristic)]:
            timings = []
            for repeat in range(args.repeats):
                begin = perf_counter()
                heuristic = heuristic_type(end, city) if heuristic_type else None
                search_problem = aStarReduction(problem, heuristic) if heuristic else problem
                ready = perf_counter()
                search = UniformCostSearch()
                search.solve(search_problem)
                finish = perf_counter()
                assert search.pathCost is not None, (name, algorithm, 'No route')
                path = [start] + search.actions
                assert checkValid(path, city, start, end, waypoints)
                cost = getTotalCost(path, city)  # Never report transformed A* cost as meters.
                if reference_cost is None:
                    reference_cost = cost
                assert math.isclose(cost, reference_cost, rel_tol=1e-9, abs_tol=1e-6)
                sample = dict(scenario=name, algorithm=algorithm, repeat=repeat + 1,
                              setup_ms=(ready-begin)*1000, search_ms=(finish-ready)*1000,
                              total_ms=(finish-begin)*1000, states=search.numStatesExplored,
                              distance_m=cost)
                runs.append(sample)
                timings.append(sample)
            row = dict(scenario=name, algorithm=algorithm, distance_m=round(cost, 3),
                       states=search.numStatesExplored, valid=True,
                       **{key: round(statistics.median(t[key] for t in timings), 3)
                          for key in ['setup_ms', 'search_ms', 'total_ms']})
            rows.append(row)
            stem = name + '_' + algorithm
            (output / (stem + '.json')).write_text(json.dumps(
                dict(path=path, waypointTags=waypoints, startTag='landmark='+start_tag,
                     endTag=end, **row), indent=2), encoding='utf-8')
            export_map(city, path, waypoints,
                       f'{name} | {algorithm} | {cost:.2f} m', output / (stem + '.html'))
            print(f'{name:20s} {algorithm:20s} {cost:9.2f} m  {search.numStatesExplored:6d} states')
    with (output / 'comparison.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / 'raw_runs.json').write_text(json.dumps(runs, indent=2), encoding='utf-8')
    metadata = dict(python=platform.python_version(), platform=platform.platform(),
                    packages={p: version(p) for p in ['osmium', 'plotly', 'pandas']},
                    repeats=args.repeats, locations=len(city.geoLocations),
                    note='Fresh heuristic per run; setup included in total. Map load, validation and HTML export excluded. States count includes goal, excludes heuristic preprocessing.')
    (output / 'environment.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Saved results to', output)


if __name__ == '__main__':
    main()
