import json

import numpy as np

from vcc_core.data import PIEResponses
from vcc_core.shared_specific import PUBLISHED_SETTING, TRANSFER_SETTING, shared_perturbations
from vcc_core.snapshot import build_snapshot


def test_compact_snapshot_keeps_shared_rows_and_hides_unused_rows(tmp_path):
    contexts = ["hepg2", "jurkat", "k562", "rpe1"]
    perturbations = ["p0", "p1", "p2", "p3", "p4", "p5"]
    preprocessed = tmp_path / "source/responses/preprocessed"
    preprocessed.mkdir(parents=True)
    ctx_ids = np.repeat(np.arange(4, dtype=np.int64), len(perturbations))
    pert_ids = np.tile(np.arange(len(perturbations), dtype=np.int64), 4)
    meta = {
        "genes": ["g0", "g1", "g2"],
        "context_to_id": {name: index for index, name in enumerate(contexts)},
        "pert_to_id": {name: index for index, name in enumerate(perturbations)},
    }
    (preprocessed / "meta.json").write_text(json.dumps(meta))
    np.save(preprocessed / "ctx_ids.npy", ctx_ids)
    np.save(preprocessed / "pert_ids.npy", pert_ids)
    rows = len(ctx_ids)
    values = np.arange(rows * 3, dtype=np.float32).reshape(rows, 3)
    np.save(preprocessed / "delta_p.npy", values)
    np.save(preprocessed / "lfc_true.npy", values.astype(np.float64))
    np.save(preprocessed / "fdr.npy", np.full((rows, 3), 0.01, dtype=np.float32))
    np.save(preprocessed / "tested.npy", np.ones((rows, 3), dtype=bool))
    np.save(preprocessed / "ctrl_means.npy", np.ones((4, 3), dtype=np.float64))

    # The two settings deliberately disagree per target: the snapshot has to keep
    # both, and shared_perturbations has to answer for the one it is asked about.
    tests = {
        TRANSFER_SETTING: {"hepg2": ["p2", "p3"], "jurkat": ["p2", "p4"], "k562": ["p2", "p3"], "rpe1": ["p2", "p4"]},
        PUBLISHED_SETTING: {"hepg2": ["p3", "p4"], "jurkat": ["p2", "p3"], "k562": ["p2", "p4"], "rpe1": ["p3", "p4"]},
    }
    for setting, by_target in tests.items():
        for target in contexts:
            folder = tmp_path / "source/splits/replogle_wdataset" / setting / target
            folder.mkdir(parents=True)
            (folder / "train.json").write_text(
                json.dumps({f"replogle.{context}": ["p0", "p1"] for context in contexts})
            )
            (folder / "test.json").write_text(json.dumps({f"replogle.{target}": by_target[target]}))

    artifact = build_snapshot(tmp_path / "source", tmp_path / "snapshot.npz")
    with np.load(artifact) as archive:
        metadata = json.loads(str(archive["metadata_json"].item()))
    assert len(metadata["delta_keys"]) > len(metadata["primary_keys"])
    assert len(metadata["primary_keys"]) == 16  # p5 is never read
    assert len(metadata["delta_keys"]) == 20
    assert sorted(metadata["splits"]) == sorted((PUBLISHED_SETTING, TRANSFER_SETTING))

    # PIEResponses expects the snapshot under the normal preprocessed path.
    destination = tmp_path / "compact/responses/preprocessed"
    destination.mkdir(parents=True)
    (destination / "pie_core_stats.npz").write_bytes(artifact.read_bytes())
    compact = PIEResponses(destination)
    assert compact.compact
    assert compact.has_delta("jurkat", "p3")
    assert compact.delta_row("jurkat", "p3") >= len(metadata["primary_keys"])
    assert not compact.has_delta("jurkat", "p5")
    assert shared_perturbations(compact, tmp_path / "unused", "hepg2") == ["p3", "p4"]
    assert shared_perturbations(compact, tmp_path / "unused", "hepg2", PUBLISHED_SETTING) == ["p3", "p4"]
    assert shared_perturbations(compact, tmp_path / "unused", "hepg2", TRANSFER_SETTING) == ["p2", "p3"]
