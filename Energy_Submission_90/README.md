# Energy 投稿材料 · 90% SOC

*Multi-Balancing-Agent Reinforcement Learning for Charging Control of Lithium-ion Batteries*

研究论文（Full Length Article）。主稿采用 [kfc 稿件](../main.tex) 和 [Tomato 的实验记录](https://github.com/Li-XuanYi/RL-for-charging/tree/0456b9be7a4686b70dc4b6b49d3e9b1ae47051fa/experiments/charging90)。6 种学习控制器均以 90% SOC 为训练和评估目标。

## 按投稿用途选择文件

- [主稿 PDF](01_Manuscript/Manuscript.pdf) 共 10 页，供作者核对。[LaTeX 源码包](01_Manuscript/Manuscript_Source.zip) 在同一层级提供主文件、参考文献、模板和 7 幅图，已解压独立编译。
- [投稿信](02_Submission/Cover_Letter.docx) 含研究意义、主要结果和约 5,900 词的估算。[Highlights](02_Submission/Highlights.docx) 含 5 条可编辑要点。
- [补充材料](02_Submission/Supplementary_Material.docx) 含表 S1–S11。下方英文说明可用于投稿系统的附件描述。
- [利益冲突声明](02_Submission/Declaration_of_Competing_Interests.docx) 为作者确认的英文文本。根据 [Energy 作者指南](https://www.sciencedirect.com/journal/energy/publish/guide-for-authors)，正式投稿时请在 [Elsevier 声明工具](https://declarations.elsevier.com/) 完成声明，上传工具生成的 Word 文件。
- [研究数据包](03_Research_Data/Research_Data.zip) 含测量、标定、逐工况和逐种子结果、图表数据与复核脚本。主稿链接至 [固定版本](https://github.com/Li-XuanYi/RL-for-charging/blob/9212171ca05aaabe9e6c691d5e1bc318cc4b5164/Energy_Submission_90/03_Research_Data/Research_Data.zip)。解压后在数据包根目录运行 `python -B verify.py`。
- [作者核对清单](04_Author_Review/Author_Checks_zh.md) 仅供作者使用，不作为附件上传。请分项选择稿件和附件，避免把整个目录传给期刊。

## Supplementary material

Discharge measurements and fitted cell parameters, test conditions, checkpoint selection, seed-level charging results, paired comparisons, component tests, safety screening and robustness across operating conditions and pack sizes at a 90% SOC target.

## Research data

Measured voltage and temperature, fitted model parameters, training and evaluation records, figure source data and a Python script for checking the reported statistics.
