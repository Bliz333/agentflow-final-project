"""Extra credit: the test reading of a WeightCode session on SCAN add-primitive "jump" (WeightCode, Sec. 4.1,
Table 2): exact match of the original network and of an edited one on the paper's 2,568 new and 1,000 old held-out
test commands, as `weightcode reproduce scan` reads the published program's network.

Run it with WeightCode's own environment (github.com/Gen-Verse/WeightCode at 297c24d), after
`uv run weightcode reproduce scan` there has downloaded the network and SCAN's files:
    <WeightCode>/.venv/bin/python read_test.py <WeightCode> <session dir>
The session's kept network (final/model.npz) is checked against the hash its run.json records.
"""
import json
import sys
from pathlib import Path

import numpy as np
from weightcode.baselines.instance_io import load_instance
from weightcode.common.identity import params_sha256
from weightcode.evalkit import scanskill as K
from weightcode.examples import scan

repo, session = Path(sys.argv[1]), Path(sys.argv[2])
downloads = repo / "out" / "scan" / "downloads"
instance = load_instance(downloads / "hf" / "weights" / "instances" / scan.INSTANCE_ID)
new, old = scan.test_rows(downloads / "scan", instance.private)  # checked against the paper's test-set hash
child = dict(np.load(session / "final" / "model.npz"))
assert params_sha256(child) == json.loads((session / "run.json").read_text())["final"]["child_sha256"]
readout = K.scan_readout_arrays(new, old, instance.forward, instance.params, child, K.EVALUATION_BATCH)
print(json.dumps({
    "new": {k: readout["new"][k] for k in ("n", "em_base", "em_child")},
    "old": {k: readout["old"][k] for k in ("n", "em_base", "em_child")},
    "gain_points": readout["gain_points"], "clean_points": readout["clean_points"],
    "weights_changed": sum(int((child[k] != v).sum()) for k, v in instance.params.items()),
    "weights": sum(int(v.size) for v in instance.params.values()),
}, indent=1))
