# 结果日志无法唯一对齐时的可验证模型选择

[论文 PDF](model-linkage-paper.pdf) · [六维评分雷达图](model-linkage-radar.png) · [立项与评分依据](plan-and-review.md)

比较的是冻结数据批次中的分类模型。所有日志错位均为模拟。


复现包包含 Lean 核心定理、Python 计算与验证器、纸面稿和三项公开任务的整数证书。研究数据上的预测及结果日志由 `benchmark.py` 生成。日志错位是固定种子的实验干预。

## 快速核验

使用 Python 3.12.3、Lean 4.24.0。建议在 Python 虚拟环境内运行。

```sh
python -m pip install -r requirements.txt
lean Linkage.lean
python check.py
python verify.py results
```

`check.py` 在 192 个小图上穷举真实匹配并包含三类负例。`verify.py` 重算已发布结果，使用每个允许边上的整数不等式、合法配对和原始/对偶目标一致性，过程中不调用匹配优化器。该校验检查实验文件中的输入与证书是否一致。重新训练可从公开数据独立重建证书输入。

## 重跑

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python benchmark.py --output replay-results
python verify.py replay-results
```

默认从源地址下载出租车和共享单车数据。可传入 `--taxi <taxis.csv>` 和 `--bike <bike.zip>` 使用已下载的文件。能耗默认使用随附的 `energy-first-2048.csv.gz`。如有官方全量 ZIP，可传入 `--energy <energy.zip>`，仍只读取最前 2,048 行。固定时间切分及种子写在源码中。

- 出租车来源为 Seaborn 示例数据中的纽约市出租车样本。SHA-256 `08d6d71784dbaa2651fee37fc03389754194c05d72d2d19cbc2c799dea6ac09d`。[taxis.csv](https://github.com/mwaskom/seaborn-data/blob/master/taxis.csv)
- 共享单车数据使用 UCI Bike Sharing 的 `hour.csv`。原始 ZIP 的 SHA-256 `b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401`。[UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
- 能耗子集来自 Luis M. Candanedo 的 UCI Appliances Energy Prediction，按照源文件行序取首 2,048 个观测并用 gzip 压缩。原始子集字节 SHA-256 `1a707ebed3145ee55d46c696e34cb4c488b2e4443207772b201884f8c098925b`。数据许可为 CC BY 4.0。[UCI Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

`paper.tex` 使用 XeLaTeX 和 Fandol 字体，可用 `tectonic paper.tex` 编译。
