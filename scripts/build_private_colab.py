"""Build the private Colab notebook and its single Drive data bundle."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src/vcc_core"
MODULES = (
    "__init__.py",
    "config.py",
    "data.py",
    "metrics.py",
    "shared_specific.py",
    "transfer.py",
    "verification.py",
    "reporting.py",
)
CHUNK_BYTES = 95_500_000
# The snapshot the bundle ships. Its size and checksum are read from the file so
# that rebuilding after a snapshot change cannot leave a stale value behind.
RELEASE_SNAPSHOT = REPO / "dist/release/pie_core_stats_v2.npz"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _add_file(archive: zipfile.ZipFile, source: Path, name: str) -> None:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o600 << 16
    info.compress_type = zipfile.ZIP_STORED if source.suffix == ".npz" else zipfile.ZIP_DEFLATED
    with source.open("rb") as input_file, archive.open(info, "w", force_zip64=True) as output_file:
        shutil.copyfileobj(input_file, output_file, length=1024 * 1024)


def build_bundle(target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    files = {
        RELEASE_SNAPSHOT: "data/responses/preprocessed/pie_core_stats.npz",
        PACKAGE / "assets/SHA256SUMS": "src/vcc_core/assets/SHA256SUMS",
        PACKAGE / "assets/priors/embeddings.npz": "src/vcc_core/assets/priors/embeddings.npz",
        PACKAGE / "assets/priors/PROVENANCE.md": "src/vcc_core/assets/priors/PROVENANCE.md",
        PACKAGE / "assets/hgnc/gene_groups.tsv": "src/vcc_core/assets/hgnc/gene_groups.tsv",
        PACKAGE / "assets/string/string_edges_perts_ge400.tsv": "src/vcc_core/assets/string/string_edges_perts_ge400.tsv",
        PACKAGE / "configs/manifest.json": "src/vcc_core/configs/manifest.json",
        PACKAGE / "configs/published_reference.json": "src/vcc_core/configs/published_reference.json",
        REPO / "docs/METHOD.md": "docs/METHOD.md",
        REPO / "docs/METRICS.md": "docs/METRICS.md",
        REPO / "docs/PREDICTIONS.md": "docs/PREDICTIONS.md",
        REPO / "THIRD_PARTY_NOTICES.md": "THIRD_PARTY_NOTICES.md",
    }
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
        for source, name in files.items():
            if not source.exists():
                raise FileNotFoundError(source)
            _add_file(archive, source, name)
        readme_info = zipfile.ZipInfo("README_PRIVATE.txt", date_time=(1980, 1, 1, 0, 0, 0))
        readme_info.create_system = 3
        readme_info.external_attr = 0o600 << 16
        readme_info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(
            readme_info,
            "VCC core private Colab runtime. Includes the checksum-pinned PIE statistics snapshot, "
            "compact model priors, metric reference values, and method documents.\n",
        )
    temporary.replace(target)
    return _sha256(target)


def write_repository_parts(bundle: Path, bundle_sha256: str, target_dir: Path) -> None:
    """Split the bundle into ordinary GitHub-safe files with no Git LFS dependency."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for old in target_dir.glob("vcc_core_private_bundle.zip.part-*"):
        old.unlink()
    parts = []
    with bundle.open("rb") as source:
        index = 0
        while block := source.read(CHUNK_BYTES):
            name = f"vcc_core_private_bundle.zip.part-{index:02d}"
            path = target_dir / name
            path.write_bytes(block)
            parts.append({"name": name, "bytes": len(block), "sha256": _sha256(path)})
            index += 1
    manifest = {
        "format": "vcc-core-private-runtime-parts-v1",
        "bundle": {"name": bundle.name, "bytes": bundle.stat().st_size, "sha256": bundle_sha256},
        "chunk_bytes": CHUNK_BYTES,
        "parts": parts,
        "snapshot": {
            "path": "data/responses/preprocessed/pie_core_stats.npz",
            "bytes": RELEASE_SNAPSHOT.stat().st_size,
            "sha256": _sha256(RELEASE_SNAPSHOT),
        },
        "github_note": "Each part is below GitHub's 100 MiB ordinary-file limit; Git LFS is not required.",
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _cell(kind: str, text: str) -> dict:
    cell = {
        "cell_type": kind,
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build_notebook(bundle_sha256: str, target: Path) -> None:
    embedded = {}
    for filename in MODULES:
        source = (PACKAGE / filename).read_text(encoding="utf-8")
        if "'''" in source:
            raise ValueError(f"cannot embed triple-single-quoted source: {filename}")
        embedded[filename] = source

    source_cell = "# 全部实现直接写在笔记本中；首次运行时还原为可导入模块。\n"
    source_cell += "from pathlib import Path\n\n"
    source_cell += 'SOURCE_DIR = RUNTIME_ROOT / "src" / "vcc_core"\n'
    source_cell += "SOURCE_DIR.mkdir(parents=True, exist_ok=True)\n"
    source_cell += "EMBEDDED_SOURCES = {\n"
    for filename, source in embedded.items():
        source_cell += f"    {filename!r}: r'''{source}''',\n"
    source_cell += "}\n\n"
    source_cell += "for filename, source in EMBEDDED_SOURCES.items():\n"
    source_cell += '    (SOURCE_DIR / filename).write_text(source, encoding="utf-8")\n'
    source_cell += 'print(f"已写入 {len(EMBEDDED_SOURCES)} 个实现模块：{SOURCE_DIR}")\n'

    cells = [
        _cell(
            "markdown",
            """# VCC 核心结果：私有 Colab 一键复现

这个笔记本不访问 GitHub，也不需要 Hugging Face 登录。八参数迁移、13 个指标、共享／特异评测、核验和报告代码全部直接写在本笔记本中。

私有协作者只需要拥有同一个私有 Google Drive 文件夹的读取权限，并在其中同时看到本笔记本和 `vcc_core_private_bundle.zip`。笔记本默认从 `MyDrive/VCC/vcc_core_private_bundle.zip` 读取运行数据。首次找不到数据包时，下面的单元会提供一次性的上传按钮；上传后可在 Drive 中保存一份供下一次运行使用。

选择一个普通 CPU 运行时即可。完整计算需要数分钟。运行结束后表、图和 HTML 报告会直接显示；所有文件位于本会话的 `/content/vcc_core_private/results`。
""",
        ),
        _cell(
            "code",
            """# 私有 Drive 模式；也可以只运行后面的单元并上传本地数据包。
import os
import shutil
import sys
from pathlib import Path

try:
    from google.colab import drive, files
    IN_COLAB = True
except ImportError:
    drive = files = None
    IN_COLAB = False

RUNTIME_ROOT = Path(os.environ.get("VCC_CORE_RUNTIME", "/content/vcc_core_private"))
DRIVE_FOLDER = Path("/content/drive/MyDrive/VCC")
DRIVE_BUNDLE = DRIVE_FOLDER / "vcc_core_private_bundle.zip"
LOCAL_BUNDLE = Path("/content/vcc_core_private_bundle.zip")
REPO_BUNDLE = Path.cwd() / "dist/private/vcc_core_private_bundle.zip"
RESULT_ROOT = Path(os.environ.get("VCC_CORE_RESULTS", str(RUNTIME_ROOT / "results")))

if IN_COLAB:
    drive.mount("/content/drive", force_remount=False)
print("Colab:", IN_COLAB, "| runtime:", RUNTIME_ROOT)
""",
        ),
        _cell(
            "code",
            f"""# 解析并安装一个私有运行数据包。整个数据包只保存输入数据和文档，不保存本次答案。
import hashlib
import os
from pathlib import Path
from zipfile import ZipFile

EXPECTED_BUNDLE_SHA256 = {bundle_sha256!r}
candidates = []
if os.environ.get("VCC_CORE_PRIVATE_BUNDLE"):
    candidates.append(Path(os.environ["VCC_CORE_PRIVATE_BUNDLE"]))
candidates.extend([DRIVE_BUNDLE, LOCAL_BUNDLE, REPO_BUNDLE])
bundle = next((path for path in candidates if path.exists()), None)

if bundle is None and IN_COLAB:
    print("没有在私有 Drive 找到数据包。请选择本地的 vcc_core_private_bundle.zip，只需上传一次。")
    uploaded = files.upload()
    if not uploaded:
        raise RuntimeError("没有收到私有运行数据包")
    uploaded_name = next(iter(uploaded))
    bundle = Path("/content") / uploaded_name
    if DRIVE_FOLDER.exists() and not DRIVE_BUNDLE.exists():
        shutil.copy2(bundle, DRIVE_BUNDLE)
        print("已同时保存到私有 Drive：", DRIVE_BUNDLE)

if bundle is None or not bundle.exists():
    raise FileNotFoundError("先设置 VCC_CORE_PRIVATE_BUNDLE，或把 vcc_core_private_bundle.zip 放到私有 Drive 的 VCC 文件夹")

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

actual = sha256_file(bundle)
if actual != EXPECTED_BUNDLE_SHA256:
    raise RuntimeError(f"数据包校验失败：期望 {{EXPECTED_BUNDLE_SHA256}}，实际 {{actual}}")
print("数据包：", bundle)
print("SHA-256：", actual)
RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
with ZipFile(bundle) as archive:
    for name in archive.namelist():
        if name.startswith("/") or ".." in Path(name).parts:
            raise RuntimeError(f"不安全的归档路径：{{name}}")
    archive.extractall(RUNTIME_ROOT)
print("私有数据已解压到：", RUNTIME_ROOT)
""",
        ),
        _cell("code", source_cell),
        _cell(
            "code",
            """# 从私有输入重新拟合、计算指标、核验并生成报告；不下载任何外部数据。
import hashlib
import json
from pathlib import Path

SRC = str(RUNTIME_ROOT / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from vcc_core.config import manifest, package_root
from vcc_core.data import sha256
from vcc_core.reporting import write_report
from vcc_core.shared_specific import evaluate_baseline, evaluate_model
from vcc_core.transfer import run_transfer
from vcc_core.verification import verify_run

data_dir = RUNTIME_ROOT / "data"
snapshot = data_dir / "responses" / "preprocessed" / "pie_core_stats.npz"
if not snapshot.exists():
    raise FileNotFoundError(snapshot)

package = package_root()
expected = {}
for line in (package / "assets/SHA256SUMS").read_text().splitlines():
    digest, relative = line.split(maxsplit=1)
    expected[relative.lstrip("*")] = digest
checked_files = {}
for relative in (
    "configs/manifest.json",
    "assets/priors/embeddings.npz",
    "assets/hgnc/gene_groups.tsv",
    "assets/string/string_edges_perts_ge400.tsv",
):
    path = package / relative
    digest = sha256(path)
    if digest != expected.get(relative):
        raise RuntimeError(f"发布资产校验失败：{relative}")
    checked_files[relative] = {"sha256": digest, "bytes": path.stat().st_size}

RESULT_ROOT.mkdir(parents=True, exist_ok=True)
print("第 1 步：用供体响应重新拟合四折八参数模型并计算 13 个指标……", flush=True)
run_transfer(data_dir, RESULT_ROOT, steps=400)
print("第 2 步：计算共享／特异分解和其他三系均值基线……", flush=True)
evaluate_baseline(data_dir, RESULT_ROOT / "shared_specific")
evaluate_model(
    data_dir,
    RESULT_ROOT / "transfer",
    RESULT_ROOT / "shared_specific",
    model="eight_parameter_transfer",
)

snapshot_manifest = {
    str(snapshot.relative_to(data_dir)): {"sha256": sha256(snapshot), "bytes": snapshot.stat().st_size}
}
manifest_payload = {
    "datasets": manifest()["datasets"],
    "data_dir": str(data_dir.resolve()),
    "files": checked_files,
    "downloaded_files": snapshot_manifest,
}
(RESULT_ROOT / "run_manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\\n")
verified = verify_run(RESULT_ROOT)
write_report(RESULT_ROOT)
print(f"完成：{len(verified['checks'])} 项自动核验全部通过。结果目录：{RESULT_ROOT}")
""",
        ),
        _cell(
            "code",
            """# 直接查看八参数、共享／特异结果和权重图。
import pandas as pd
from IPython.display import Image, Markdown, display

weights = pd.read_csv(RESULT_ROOT / "learned_parameters.csv")
display(weights)
report = (RESULT_ROOT / "report.md").read_text(encoding="utf-8")
display(Markdown(report))
display(Image(filename=str(RESULT_ROOT / "learned_weights.png")))
print("完整 HTML：", RESULT_ROOT / "report.html")
""",
        ),
        _cell(
            "markdown",
            """## 私有协作方式

1. 笔记本所有者和协作者把 `vcc_core_private_bundle.zip` 放到同一个私有 Drive 文件夹 `My Drive/VCC/`。协作者需要对这个文件夹有读取权限；如果由协作者重新运行并把新结果写回 Drive，则需要编辑权限。
2. 把本笔记本也保存在这个私有文件夹，通过 Colab 的“共享”只邀请同事。仅共享笔记本不会自动共享 Drive 数据包，数据和笔记本必须分别位于协作者有权限的 Drive 位置。
3. 每次新运行时，Colab 从数据包恢复输入并重新拟合、重新计算；结果不依赖 GitHub、公开 Release 或上一次运行的缓存。

自定义位置时可以设置 `VCC_CORE_PRIVATE_BUNDLE` 环境变量，或在第一个配置单元把 `DRIVE_BUNDLE` 改成实际路径。
""",
        ),
    ]
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "vcc_core": {"bundle_sha256": bundle_sha256, "visibility": "private"},
        },
        "cells": cells,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    bundle = REPO / "dist/private/vcc_core_private_bundle.zip"
    notebook = REPO / "notebooks/VCC_Core_Private_Colab.ipynb"
    digest = build_bundle(bundle)
    write_repository_parts(bundle, digest, REPO / "private_runtime")
    build_notebook(digest, notebook)
    print(f"Bundle: {bundle} ({bundle.stat().st_size} bytes, sha256 {digest})")
    print(f"Notebook: {notebook} ({notebook.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
