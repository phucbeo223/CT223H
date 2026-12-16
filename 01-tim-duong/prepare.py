"""Export saved results to the offline report."""
import csv
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROUTE = HERE / 'route'
ASSETS = HERE / 'web'
ASSETS.mkdir(exist_ok=True)
(ASSETS / 'docs').mkdir(exist_ok=True)
(ASSETS / 'figures').mkdir(exist_ok=True)

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))

def read_plot(path):
    content = path.read_text(encoding='utf-8')
    pos = content.rindex('Plotly.newPlot(') + len('Plotly.newPlot(')
    decoder = json.JSONDecoder()
    _, end = decoder.raw_decode(content[pos:].lstrip())
    tail = content[pos:].lstrip()[end:].lstrip().removeprefix(',').lstrip()
    traces, _ = decoder.raw_decode(tail)
    return traces

routes = []
roads = None
for row in read_csv(ROUTE / 'results' / 'comparison.csv'):
    stem = row['scenario'] + '_' + row['algorithm']
    record = json.loads((ROUTE / 'results' / (stem + '.json')).read_text())
    traces = read_plot(ROUTE / 'results' / (stem + '.html'))
    if roads is None:
        roads = [[round(x, 7), round(y, 7)] if x is not None else None
                 for x, y in zip(traces[0]['x'], traces[0]['y'])]
    record['coordinates'] = list(zip(traces[1]['x'], traces[1]['y']))
    record['markers'] = [{'name': t['name'], 'x': t['x'][0], 'y': t['y'][0]}
                         for t in traces[2:]]
    routes.append(record)

docs = {
    'route-solution.md': ROUTE / 'LOI_GIAI.md',
    'route-guide.md': ROUTE / 'HUONG_DAN_CHAY.md',
    'route-submission.py': ROUTE / 'submission.py',
    'route-tests.py': ROUTE / 'test_project.py',
    'route-comparison.csv': ROUTE / 'results' / 'comparison.csv',
    'route-raw-runs.json': ROUTE / 'results' / 'raw_runs.json',
    'route-environment.json': ROUTE / 'results' / 'environment.json',
}
for name, source in docs.items():
    shutil.copy2(source, ASSETS / 'docs' / name)
for name in ['2b_gates.png', '2b_oval.png', '3c_rains.png']:
    shutil.copy2(ROUTE / 'minh_chung' / name, ASSETS / 'figures' / name)


data = {'routes': routes, 'roads': roads,
        'routeEnvironment': json.loads((ROUTE / 'results' / 'environment.json').read_text())}
(ASSETS / 'data.js').write_text('window.ROUTE_DATA=' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n', encoding='utf-8')
print('Exported 01-tim-duong/web/data.js')
