"""Bring the paper's scanskill instance ncc5c260f (HF weights/instances/ncc5c260f, wrsi.* formats) into this store.
WeightCode's own routes do not rebuild it (train_scan.py trains another network; building an instance needs the
trained model's own private record in the models store, which the dataset does not publish), so this copies the
dataset's instance, as section 4 of ../README.md says:
    <WeightCode>/.venv/bin/python import_instance.py <WeightCode>/out/scan/downloads/hf/weights/instances/ncc5c260f

Byte copies: model.npz, forward.py, evidence.npz. Namespace-only rewrites (wrsi.* -> weightcode.*): task.json,
model_spec.json, private.json; private.json's host paths are relocated from /home/boom/wrsi_store to this store and
its task/model_spec hashes recomputed. Every rewritten file is checked against what the current code writes or
derives; anything else differing aborts. Then index.json + changes.jsonl as build_scan_instances writes them.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from weightcode.common.identity import load_params, params_sha256
from weightcode.common.paths import private_dir
from weightcode.data import scan as S
from weightcode.data.store import dataset_json_path, models_dir, split_path
from weightcode.evalkit import scanskill as K
from weightcode.evalkit.targets import file_sha256, json_text, write_json_atomic
from weightcode.patch import Limits

SRC = Path(sys.argv[1])
ID = "ncc5c260f"
OLD_ROOT = "/home/boom/wrsi_store/private"

src_private = json.loads((SRC / "private.json").read_text())
assert src_private["instance_id"] == ID and src_private["schema"] == "wrsi.instance_private.scanskill.v1"

# task.json: must equal the current code's build_scan_task after the namespace rename
task_old = (SRC / "task.json").read_text(encoding="utf-8")
task_new = json_text(K.build_scan_task("addprim_jump", Limits()))
renamed = task_old.replace('"wrsi.task.composeskill.v1"', '"weightcode.task.composeskill.v1"') \
                  .replace('"wrsi.patch.v0"', '"weightcode.patch.v0"')
assert renamed == task_new, "task.json differs from the current build beyond the namespace"

spec_old = (SRC / "model_spec.json").read_text(encoding="utf-8")
assert spec_old.count("wrsi.") == 1
spec_new = spec_old.replace('"wrsi.model_spec.v0"', '"weightcode.model_spec.v0"')
assert "wrsi" not in spec_new

params = load_params(SRC / "model.npz")
assert params_sha256(params) == src_private["model_sha256"]
from weightcode.models.scan_export import build_spec  # noqa: E402
from weightcode.models.train_scan import SIZE_STEPS  # noqa: E402

rebuilt = json.loads(json.dumps(build_spec(src_private["model_id"], SIZE_STEPS[src_private["base_size_step"]]
                                           .model_config(), params)))
assert json.loads(spec_new) == rebuilt, "model_spec.json differs from the spec the current code builds"

root = K.scan_instances_root()
dest = root / ID
assert not dest.exists(), f"{dest} exists"
staging = root / f".tmp-{ID}"
staging.mkdir()
for name in ("model.npz", "forward.py", "evidence.npz"):
    shutil.copyfile(SRC / name, staging / name)
(staging / "task.json").write_text(task_new, encoding="utf-8")
(staging / "model_spec.json").write_text(spec_new, encoding="utf-8")

new_root = str(private_dir())
private = dict(src_private)
private["schema"] = K.PRIVATE_SCHEMA
for key in ("train", "vcheck", "vselect", "oldcheck", "oldselect"):
    split = {"train": "train", "vcheck": "V_check", "vselect": "V_select", "oldcheck": "old_check",
             "oldselect": "old_select"}[key]
    local = split_path(S.DATASET, split, "addprim_jump")
    assert private[f"{key}_path"] == f"{OLD_ROOT}/scan/conditions/addprim_jump/splits/{split}.npz"
    assert file_sha256(local) == private[f"{key}_sha256"], f"{local}: file hash differs from the paper's"
    private[f"{key}_path"] = str(local)
private["model_source_path"] = str(models_dir(S.DATASET, "addprim_jump") / private["model_id"] / "model.npz")
private["task_sha256"] = K._text_sha256(task_new)
private["model_spec_sha256"] = file_sha256(staging / "model_spec.json")
private["condition_dataset_json_sha256"] = file_sha256(dataset_json_path(S.DATASET, "addprim_jump"))
private["migrated_from"] = {"source": "huggingface Boom5426/WeightCode weights/instances/ncc5c260f",
                            "private_json_sha256": file_sha256(SRC / "private.json"),
                            "task_json_sha256": file_sha256(SRC / "task.json"),
                            "model_spec_sha256": file_sha256(SRC / "model_spec.json"),
                            "condition_dataset_json_sha256": src_private["condition_dataset_json_sha256"],
                            "rule": "wrsi.* -> weightcode.* names and host paths only"}
assert "wrsi_store" not in json.dumps({k: v for k, v in private.items() if k != "migrated_from"})
(staging / "private.json").write_text(json_text(private), encoding="utf-8")

index = K.read_scan_instance_index()
assert not index["instances"]
row = K._index_row(private)
index["instances"].append(row)
staging.rename(dest)
write_json_atomic(root / "index.json", index)
with open(root / K.CHANGES_LOG_NAME, "a", encoding="utf-8") as log:
    log.write(json.dumps({"change": "created", **row, "note": "imported from the HF dataset (namespace migration)"},
                         sort_keys=True) + "\n")

task = K.check_scan_current(dest)  # the runner's own stale check: index, task, hashes, evidence
inst = K.load_scan_instance(ID)
oracle = K.make_scan_oracle(ID)  # loads and hash-checks V_check / old_check
print(json.dumps({"instance": str(dest), "check_scan_current": "ok", "index_row": row,
                  "evidence_content_sha256": private["evidence_content_sha256"],
                  "n_params": int(sum(v.size for v in inst.params.values()))}, indent=1))
