# Journal of Energy Storage 作者核对清单

稿件题名为 *Multi-Balancing-Agent Reinforcement Learning for Charging Control of Lithium-ion Batteries*。材料见[本次投稿目录](../README.md)。本清单供作者内部使用。

## 送出前由作者确认

1. 依照[期刊作者指南](https://www.sciencedirect.com/journal/journal-of-energy-storage/publish/guide-for-authors)选择 Full Length Research Article 对应的研究论文选项。系统作者顺序和单位应与首页一致。Bing-Chuan Wang 为通讯作者，Xuanyi Li 和 Zihao Zheng 共同第一。请核实通讯地址、邮箱、作者贡献和全体作者同意转投的情况。
2. 核对利益冲突与资助信息。请在 [Elsevier 声明工具](https://declarations.elsevier.com/) 按实际情况填写，上传其生成的 Word 文件。文件夹中保留了[利益冲突声明核对文本](../02_Submission/Declaration_of_Competing_Interests.docx)。
3. 按期刊的数据政策在系统填写[公开数据集链接](https://github.com/kfckkkvivo648/MBA-RL-Battery-Charging-Data)。主文所用数据见[对应版本](https://github.com/kfckkkvivo648/MBA-RL-Battery-Charging-Data/tree/b44e6b7882b99afe058dbe299d38b21bacd217a1)。[数据包](../03_Research_Data/Research_Data.zip)还含附录实验记录。提交前核对数据存储库覆盖范围和访问权限。
4. 第 8 页列有 CRediT、资助、数据可用性及生成式 AI 使用声明。请确认实际使用范围与声明相符，核实投稿系统中的相关回答。
5. 全文保留原题。期刊建议题名突出储能研究本身，并避免过于突出具体优化技术。请由作者组确认最终题名，各项附件的题名应与主稿一致。

## 文件复核

- 摘要共 177 词，关键词 4 个。单独的 [Highlights](../02_Submission/Highlights.docx) 有 5 条。期刊鼓励提供图文摘要，本目录未另附图文摘要。
- 正文有 5 幅图和 5 张表。附录 A–E 有 1 幅图和 11 张表，已嵌入主稿，原来的独立补充表无需另传。
- 以 `texcount -inc -total main.tex` 统计，文本 4,648 词、标题 100 词、题注等 225 词。该工具的计数不等于把所有表格单元、公式或图内字符逐项相加的结果。
- [源码包](../01_Manuscript/Manuscript_Source.zip)含独立图件、主文件、分节文件和文献文件。将其解压到空目录，运行 `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`。应生成含第 11 页参考文献的主稿。
- [数据包](../03_Research_Data/Research_Data.zip)解压后可在包内运行 `python -B verify.py`，核对文件校验值和已记录的统计量。脚本无需重新训练控制器。

## 结果与编号

- 表 3、图 3–4 及附录 A 对应放电测量与拟合。电芯 1 的 2,982 个测量点中，2,981 个与模型预测匹配。
- 表 4 和附录 C 对应六种学习控制器。每种方法在 12 个工况上评估 5 个独立训练策略。MBA-RL 的平均充电时间为 2,229 s，累计 SOC 不均衡量为 151.19 SOC·s，较 Base QMIX 分别降低 17.49% 和 26.40%。
- 表 5、图 5 及表 D.2 对应消融试验。加入反事实排序后，相对仅加共享参考的版本，两个指标分别降低 19.28% 和 23.37%。表 B.2 列出了所选检查点及完整训练期间的反事实样本数。
- 表 D.1 和 E.1–E.2 为 Base QMIX 的筛选、工况和规模试验。表 E.2 的两行十二电芯结果包含重叠案例。
