"""Export formulas and independent Python reference results for Topic 3."""
import hashlib
import itertools
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'CS221_HW7_Logic'
sys.path.insert(0, str(SOURCE))
import logic
import nlparser
import submission


def ast(form):
    if isinstance(form, bool):
        return {'op': 'Boolean', 'value': form}
    op = type(form).__name__
    if op == 'Atom':
        return {'op': op, 'name': form.name, 'args': [x.name for x in form.args]}
    if op == 'Not':
        return {'op': op, 'arg': ast(form.arg)}
    if op in {'And', 'Or', 'Implies'}:
        return {'op': op, 'left': ast(form.arg1), 'right': ast(form.arg2)}
    if op in {'Forall', 'Exists'}:
        return {'op': op, 'variable': form.var.name, 'body': ast(form.body)}
    raise ValueError(op)


def reference(form, domain, facts):
    grounded = logic.propositionalize([form], [logic.Constant(x) for x in domain])
    atoms = {logic.Atom(name, *args) for name, args in facts}
    return all(item if isinstance(item := logic.universal_interpret(f), bool)
               else logic.interpret_form(item, atoms) for f in grounded)


def formula_record(key, title, form):
    return {'id': key, 'title': title, 'ast': ast(form), 'python': str(form)}


propositions = []
for key, title, names in [
    ('1a', 'Mùa hè ở California thì không mưa', ['Summer', 'California', 'Rain']),
    ('1b', 'Ướt khi và chỉ khi mưa hoặc bật vòi phun', ['Wet', 'Rain', 'Sprinklers']),
    ('1c', 'Ban ngày hoặc ban đêm, nhưng không đồng thời', ['Day', 'Night']),
]:
    form = getattr(submission, 'formula' + key)()
    row = formula_record(key, title, form)
    row['atoms'] = names
    row['truthTable'] = []
    for values in itertools.product([False, True], repeat=len(names)):
        facts = [(name, []) for name, value in zip(names, values) if value]
        row['truthTable'].append({'values': list(values), 'result': reference(form, [], facts)})
    propositions.append(row)

first_order = [formula_record(key, title, getattr(submission, 'formula' + key)())
               for key, title in [('2a', 'Mỗi người đều có cha/mẹ'),
                                  ('2b', 'Có ít nhất một người không có con'),
                                  ('2c', 'Định nghĩa quan hệ cha'),
                                  ('2d', 'Định nghĩa quan hệ cháu gái')]]
liar_forms, liar_query = submission.liar()
people = ['mark', 'john', 'nicole', 'susan']
liar_models = logic.perform_model_checking(liar_forms, True, objects=[logic.Constant(x) for x in people])
liar = {'formulas': [ast(f) for f in liar_forms], 'query': ast(liar_query),
        'models': [sorted(map(str, m)) for m in liar_models], 'people': people}
# All 256 assignments and six independent law evaluations come from Python.
liar['assignments'] = []
for bits in itertools.product([False, True], repeat=8):
    facts = [(predicate, [person]) for offset, predicate in [(0, 'TellTruth'), (4, 'CrashedServer')]
             for i, person in enumerate(people) if bits[offset+i]]
    liar['assignments'].append({'values': list(bits), 'laws': [reference(f, people, facts) for f in liar_forms]})

int_forms, int_query = submission.ints()
integers = {'formulas': [ast(f) for f in int_forms], 'query': ast(int_query), 'pythonQuery': str(int_query)}

rules = [submission.create_rule1(), submission.create_rule2(), submission.create_rule3()]
grammar = nlparser.create_base_english_grammar() + rules
processor = nlparser.create_base_language_processor()
parser_examples = []
for sentence in ['Every person likes some cat.', 'There is some cat that every person likes.',
                 'If a person likes a cat then the former feeds the latter.',
                 'Jon is a person.', 'Garfield is a cat.', 'Jon likes Garfield?',
                 'Is Jon a person?', 'Every cat is a mammal.', 'Jon feeds some cat.']:
    derivations = nlparser.parse_utterance(nlparser.Utterance(sentence, processor), grammar)
    assert derivations, sentence
    mode, form = derivations[0].form
    parser_examples.append({'sentence': sentence, 'mode': mode, 'ast': ast(form), 'python': str(form)})

parser_corpus = []
nouns, verbs = ['cat', 'tabby', 'mammal', 'person'], ['likes', 'feeds']
for n1, v1, n2 in itertools.product(nouns, verbs, nouns):
    for rule, sentence, args in [
        (rules[0], f'Every {n1} {v1} some {n2}.', [n1, v1, n2]),
        (rules[1], f'There is some {n1} that every {n2} {v1}.', [n1, n2, v1]),
    ]:
        parser_corpus.append({'sentence': sentence, 'ast': ast(rule.sem(args))})
    for v2 in verbs:
        sentence = f'If a {n1} {v1} a {n2} then the former {v2} the latter.'
        parser_corpus.append({'sentence': sentence, 'ast': ast(rules[2].sem([n1, v1, n2, v2]))})

# Finite-domain examples independently evaluated by the supplied Python engine.
fol_cases = []
domain = ['jon', 'garfield']
for entry in first_order:
    form = getattr(submission, 'formula' + entry['id'])()
    for facts in [[], [('Person', ['jon'])], [('Person', ['jon']), ('Parent', ['jon', 'garfield'])],
                  [('Parent', ['jon', 'garfield']), ('Male', ['garfield'])],
                  [('Parent', ['jon', 'garfield']), ('Male', ['garfield']), ('Father', ['jon', 'garfield'])],
                  [('Child', ['jon', 'garfield']), ('Child', ['garfield', 'jon']), ('Female', ['jon'])]]:
        fol_cases.append({'formula': entry['id'], 'domain': domain, 'facts': facts, 'result': reference(form, domain, facts)})

report = json.loads((SOURCE / 'grader-basic.json').read_text())
tests = report['tests']
regular = [t for t in tests if not t['number'].startswith('5')]
extra = [t for t in tests if t['number'].startswith('5')]
grading = {'score': sum(t['score'] for t in regular), 'max': sum(t['max_score'] for t in regular),
           'extraScore': sum(t['score'] for t in extra), 'extraMax': sum(t['max_score'] for t in extra),
           'tests': len(tests), 'python': platform.python_version(),
           'checkedAt': datetime.now(timezone.utc).isoformat(), 'scope': 'local basic grader; written answers not graded',
           'cases': [{'id': t['number'], 'score': t['score'], 'max': t['max_score']} for t in tests]}

data = {'propositions': propositions, 'firstOrder': first_order, 'liar': liar, 'integers': integers,
        'parserExamples': parser_examples, 'parserCorpus': parser_corpus, 'folCases': fol_cases, 'grading': grading,
        'sourceSha256': hashlib.sha256((SOURCE / 'submission.py').read_bytes()).hexdigest()}
(HERE / 'logic-data.js').write_text('window.LOGIC_DATA=' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n', encoding='utf-8')

docs = HERE / 'assets' / 'docs'
for original, name in [('submission.py', 'logic-submission.py'), ('logic.py', 'logic-engine.py'),
                       ('nlparser.py', 'logic-nlparser.py'), ('hw7_logic_writeup.tex', 'logic-writeup.tex'),
                       ('grader-basic.json', 'logic-grader.json'), ('grader-output.txt', 'logic-grader.txt')]:
    shutil.copy2(SOURCE / original, docs / name)
with ZipFile(docs / 'logic-source.zip', 'w', ZIP_DEFLATED) as archive:
    for file in sorted(SOURCE.rglob('*')):
        if file.is_file() and not any(p.startswith('.') or p == '__pycache__' for p in file.relative_to(SOURCE).parts):
            archive.write(file, Path('CS221_HW7_Logic') / file.relative_to(SOURCE))
print(f'Exported logic formulas, {len(liar_models)} liar model, {len(parser_corpus)} grammar cases; grader {grading["score"]}/{grading["max"]} + {grading["extraScore"]}/{grading["extraMax"]}.')
