from vcc_core.config import package_root
from vcc_core.data import sha256


def test_release_assets_exist_and_are_nonempty():
    root = package_root() / "assets"
    edges = root / "string/string_edges_perts_ge400.tsv"
    families = root / "hgnc/gene_groups.tsv"
    priors = root / "priors/embeddings.npz"
    assert edges.exists() and edges.stat().st_size > 1_000_000
    assert families.exists() and families.stat().st_size > 500_000
    assert priors.exists() and priors.stat().st_size > 1_000_000
    assert len(sha256(priors)) == 64
