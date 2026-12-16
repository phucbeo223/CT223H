"""Run the supplied grader with model loading restricted to its data classes."""
import os
import pickle
import runpy
from pathlib import Path

import logic

ROOT = Path(__file__).resolve().parent


class ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'logic' and name in {'Atom', 'Constant', 'Variable'}:
            return getattr(logic, name)
        raise pickle.UnpicklingError(f'Unexpected model class: {module}.{name}')


def load_model(file, **kwargs):
    return ModelUnpickler(file, **kwargs).load()


if __name__ == '__main__':
    os.chdir(ROOT)
    pickle.load = load_model
    runpy.run_path(str(ROOT / 'grader.py'), run_name='__main__')
