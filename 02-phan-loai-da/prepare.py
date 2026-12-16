"""Export saved results to the offline report."""
import csv
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIN = HERE / 'SkinCancerViT'
SUITE = SKIN / 'PICTURE' / 'benchmark_8models_before_after'
ASSETS = HERE / 'web'
ASSETS.mkdir(exist_ok=True)
(ASSETS / 'docs').mkdir(exist_ok=True)
(ASSETS / 'figures').mkdir(exist_ok=True)
(ASSETS / 'samples').mkdir(exist_ok=True)

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))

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
    'skin-training.md': SKIN / 'TRAINING.md',
    'skin-benchmark.md': SKIN / 'BENCHMARK_6_MODELS.md',
    'skin-comparison.csv': SUITE / 'before_after_8models.csv',
    'skin-verification.json': SUITE / 'verification.json',
    'skin-before-provenance.json': SUITE / 'before' / 'provenance.json',
    'skin-after-provenance.json': SUITE / 'after' / 'provenance.json',
}
for name, source in docs.items():
    shutil.copy2(source, ASSETS / 'docs' / name)

data = {'models': models, 'matrices': matrices, 'samples': samples, 'labels': labels,
        'dataset': json.loads((SKIN / 'results' / 'ham10000' / 'data' / 'data_report.json').read_text())}
(ASSETS / 'data.js').write_text('window.SKIN_DATA=' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n', encoding='utf-8')
print('Exported 02-phan-loai-da/web/data.js')
