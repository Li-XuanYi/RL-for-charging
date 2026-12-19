# MBA-RL 英文稿与投稿材料

本版采用 90% SOC 目标。请勿与早期 80% 版本混用。

- 01_Manuscript 包含 9 页英文稿和独立源码包。将源码包解压到同一目录，在该目录运行 `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`。
- 02_Submission 包含投稿信、Highlights 和含 10 张表的补充材料，均为英文 Word 文件。
- 03_Research_Data 包含放电与拟合记录、第 4.2 节两组示例、主实验与消融结果、固定规则比较、Base QMIX 补充实验及核验脚本。解压后运行 `python verify.py` 可复算汇总指标，无需重新训练。
- 04_Author_Review 供作者内部核对，请勿随稿上传。
