# Energy 投稿初稿

本稿采用 Tomato 的 80% SOC 主对比，保留 Base QMIX 的 90% SOC 支撑实验。论文题目为 *Multi-Balancing-Agent Reinforcement Learning for Charging Control of Lithium-ion Batteries*。当前为投稿初稿，尚未提交期刊或存入研究数据仓库。

## 文件位置

1. [主稿 PDF](01_Manuscript/Manuscript.pdf) 和 [LaTeX 源码包](01_Manuscript/Manuscript_Source.zip) 对应同一版。源码包以 main.tex 为入口，将正文合并到一个源文件，18 个图件及子图均单独保存。解压到空目录即可用 `latexmk -pdf main.tex` 编译。单独上传图片时可从压缩包取得 Figure_1 至 Figure_7 各文件。
2. [投稿信](02_Submission/Cover_Letter.docx) 按 Full Length Article 拟写。[Highlights](02_Submission/Highlights.docx) 共 5 条。[补充材料](02_Submission/Supplementary_Material.docx) 共 5 页，含 11 张可编辑表。投稿系统附件说明可用下方英文。
3. [研究数据](03_Research_Data/Research_Data.zip) 包含三电芯实测记录、控制模型参数、完整的 80% 评估数据和相应的 90% 支撑实验记录。图 7 的逐工况、逐种子、汇总和回放数据位于压缩包内的 `04_Figure_7_80/`。解压后阅读 README.md，运行 `python -B verify.py` 即可复核校验和及结果。数据包尚未上传数据库。
4. [作者核对清单](04_Author_Review/Author_Checks_zh.md) 仅供内部使用。投稿前优先核对表 3，再确认作者贡献、利益冲突声明和数据链接。

## Supplementary material

Cell measurements and SPMe parameters, validation checkpoints, initial SOCs, seed-level charging results and fixed-rule comparisons at the 80% target, with safety, ablation, robustness and pack-size tests of Base QMIX at the 90% target.

## 后续修改

日常编辑根目录下的 [main.tex](../main.tex) 和 [sections](../sections)，图片仍在 [figures](../figures)。本目录是静态副本。更换流程图或实验结果后，请同步更新对应数据、补充材料、投稿信、Highlights 和提交用源码包。内部核对资料请单独保管。

[Energy 作者指南](https://www.sciencedirect.com/journal/energy/publish/guide-for-authors)

[Elsevier 利益冲突声明工具](https://declarations.elsevier.com/)
