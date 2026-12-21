# VCC core reproduction

复现四种细胞系的八参数响应迁移模型，以及共享／细胞系特异响应评估。

## 运行

需要 **Python 3.10+**，普通 CPU 即可。点击 **Code → Download ZIP**，解压并在项目文件夹中打开终端，执行：

```bash
python -m pip install -e .
python scripts/reproduce_private.py
```

完成后，用浏览器打开 **`results/report.html`**。

项目已包含运行数据；安装依赖需要联网，之后计算可离线运行。请下载整个项目，保留 `private_runtime/` 下的全部数据分片。若系统没有 `python` 命令，可改用 `python3`。

核对结果（可选）：

```bash
python scripts/compare_results.py
```

## 代码与方法

- [核心代码](src/vcc_core/)：七个相似度权重和一个温度参数，使用 NumPy 梯度与 Adam，只用供体标签拟合。
- [方法](docs/METHOD.md) · [指标](docs/METRICS.md) · [数据来源](docs/DATA.md) · [其他模型评分接口](docs/PREDICTIONS.md)
- [复算值与论文参考值的区别](docs/REFERENCE_RESULTS.md)：缺少预测文件的外部模型仅列论文参考值。
- [完整文档](docs/README.md)

## TabICL 五源复现

用五种知识来源（ESM2、STRING、DepMap、扰动文本、NCBI 文本）加基础表达，让冻结的 TabICL 预测留出细胞系的扰动响应；四折结果在 [`expected_results/tabicl/`](expected_results/tabicl/)。

```bash
python -m pip install -r requirements-tabicl.txt && python -m pip install -e . --no-deps   # 或 conda env create -f environment.yml
python scripts/tabicl/download_data.py --with-de
python scripts/tabicl/build_raw_pvalues.py      # 原始 p 值，由 PIE 公开的 de/*.parquet 重建
scripts/tabicl/run_tabicl.sh data/checkpoints/tabicl-regressor-v2-20260212.ckpt data/raw_pvalues_pie_20c9fae.npy
```

需要 GPU。TabICL 检查点引用公开的 Hugging Face `jingang/TabICL` 中的 `tabicl-regressor-v2-20260212.ckpt`（SHA-256 见文档，运行时核对），不随仓库分发。完整说明、校验范围和未验证部分见 [docs/TABICL.md](docs/TABICL.md)。随机种子固定为 42（[`configs/tabicl/five_source.json`](configs/tabicl/five_source.json)）。
