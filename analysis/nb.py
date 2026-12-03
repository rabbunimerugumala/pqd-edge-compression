"""Load code cells from the main notebook so the analysis scripts reuse exactly the same generator,
models and evaluation code as the experiment. Cells are numbered from 1 as in the notebook headers."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_NB = json.load(open(os.path.join(ROOT, "PQD_compression_full_experiment.ipynb"), encoding="utf-8"))
_CELLS = ["".join(c["source"]) for c in _NB["cells"] if c["cell_type"] == "code"]
def cells(first, last):
    return "\n".join(_CELLS[first - 1:last])
