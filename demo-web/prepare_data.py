"""Build a portable, offline presentation from the two original assignments."""
import csv
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROUTE = ROOT / 'Route_Planning_ban_giao' / 'route'
SKIN = ROOT / 'SkinCancerViT'
SUITE = SKIN / 'PICTURE' / 'benchmark_8models_before_after'
ASSETS = HERE / 'assets'
ASSETS.mkdir(exist_ok=True)
(ASSETS / 'docs').mkdir(exist_ok=True)
(ASSETS / 'figures').mkdir(exist_ok=True)
(ASSETS / 'samples').mkdir(exist_ok=True)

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

models = read_csv(SUITE / 'before_after_8models.csv')
for record in models:
    for key in record:
        if key != 'model':
            record[key] = float(record[key])

matrices = {}
for condition in ['before', 'after']:
    matrices[condition] = {}
    for record in read_csv(SUITE / condition / 'confusion_matrix_counts.csv'):
        matrices[condition].setdefault(record['model'], []).append(record)
    for name in ['learning_curves.png', 'confusion_matrices.png', 'roc_curves.png',
                 'precision_recall_curves.png', 'per_class_metrics.png']:
        shutil.copy2(SUITE / condition / name, ASSETS / 'figures' / (condition + '_' + name))
shutil.copy2(SUITE / 'before_after_8models_metrics.png', ASSETS / 'figures' / 'comparison.png')

# Saved test predictions: never run training or pretend to infer in the browser.
provenance = json.loads((SUITE / 'after' / 'provenance.json').read_text())
predictions = {}
for source in provenance['sources']:
    relative = source['predictions'].replace('D:\\SkinCancerViT\\', '').replace('\\', '/')
    predictions[source['model']] = read_csv(SKIN / relative)
labels = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
test_meta = {r['image_id']: r for r in read_csv(SKIN / 'results' / 'ham10000' / 'data' / 'test.csv')}
reference = predictions['ViT-B/16']
chosen = []
for label in labels:
    chosen.append(next(r['image_id'] for r in reference if r['dx'] == label and r['dx'] == r['predicted_dx']))
chosen.extend([r['image_id'] for r in reference if r['dx'] != r['predicted_dx']][:2])
samples = []
for image_id in chosen:
    meta = test_meta[image_id]
    relative = meta['image_path'].replace('D:\\SkinCancerViT\\', '').replace('\\', '/')
    image = SKIN / relative
    if not image.exists():
        alternatives = list((SKIN / 'data').glob('**/' + image_id + '.jpg'))
        if not alternatives:
            raise FileNotFoundError(image_id)
        image = alternatives[0]
    shutil.copy2(image, ASSETS / 'samples' / (image_id + '.jpg'))
    saved = {}
    for name, records in predictions.items():
        prediction = next(r for r in records if r['image_id'] == image_id)
        saved[name] = {'label': prediction['predicted_dx'],
                       'probabilities': [float(prediction['prob_' + label]) for label in labels]}
    samples.append({'id': image_id, 'label': meta['dx'], 'age': meta['age'],
                    'localization': meta['localization'], 'predictions': saved})

docs = {
    'route-solution.md': ROUTE / 'LOI_GIAI.md',
    'route-guide.md': ROUTE / 'HUONG_DAN_CHAY.md',
    'route-submission.py': ROUTE / 'submission.py',
    'route-tests.py': ROUTE / 'test_project.py',
    'route-comparison.csv': ROUTE / 'results' / 'comparison.csv',
    'route-raw-runs.json': ROUTE / 'results' / 'raw_runs.json',
    'route-environment.json': ROUTE / 'results' / 'environment.json',
    'skin-training.md': SKIN / 'TRAINING.md',
    'skin-benchmark.md': SKIN / 'BENCHMARK_6_MODELS.md',
    'skin-comparison.csv': SUITE / 'before_after_8models.csv',
    'skin-verification.json': SUITE / 'verification.json',
    'skin-before-provenance.json': SUITE / 'before' / 'provenance.json',
    'skin-after-provenance.json': SUITE / 'after' / 'provenance.json',
}
for name, source in docs.items():
    shutil.copy2(source, ASSETS / 'docs' / name)
for name in ['2b_gates.png', '2b_oval.png', '3c_rains.png']:
    shutil.copy2(ROUTE / 'minh_chung' / name, ASSETS / 'figures' / name)

data = {'routes': routes, 'roads': roads, 'models': models, 'matrices': matrices,
        'samples': samples, 'labels': labels,
        'dataset': json.loads((SKIN / 'results' / 'ham10000' / 'data' / 'data_report.json').read_text()),
        'routeEnvironment': json.loads((ROUTE / 'results' / 'environment.json').read_text())}
(HERE / 'data.js').write_text('window.LAB_DATA=' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n', encoding='utf-8')
print(f'Exported {len(routes)} routes, {len(models)} models, {len(samples)} samples; all assets are local.')
