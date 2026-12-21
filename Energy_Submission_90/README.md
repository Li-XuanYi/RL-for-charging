# Energy 投稿材料 · 90% SOC

*Multi-Balancing-Agent Reinforcement Learning for Charging Control of Lithium-ion Batteries*

研究论文（Full Length Article）。主稿采用 [kfc 稿件](../main.tex)，数据见[公开数据集](https://github.com/kfckkkvivo648/MBA-RL-Battery-Charging-Data)。6 种学习控制器均以 90% SOC 为训练和评估目标。

## 按投稿用途选择文件

- [主稿 PDF](01_Manuscript/Manuscript.pdf) 共 9 页，供作者核对。[LaTeX 源码包](01_Manuscript/Manuscript_Source.zip) 在同一层级提供主文件、参考文献、模板和 6 幅图，已解压独立编译。
- [投稿信](02_Submission/Cover_Letter.docx) 说明共享进度参考如何指导电流选择和反事实价值排序，并报告三电芯仿真与消融结果。主稿词数估算见[作者核对清单](04_Author_Review/Author_Checks_zh.md)。[Highlights](02_Submission/Highlights.docx) 含 5 条可编辑要点。
- [补充材料](02_Submission/Supplementary_Material.docx) 含表 S1–S11。下方英文说明可用于投稿系统的附件描述。
- [利益冲突声明核对稿](02_Submission/Declaration_of_Competing_Interests.docx) 供作者核对英文文本。根据 [Energy 作者指南](https://www.sciencedirect.com/journal/energy/publish/guide-for-authors)，正式投稿时请在 [Elsevier 声明工具](https://declarations.elsevier.com/) 完成声明，随后在 Attach/Upload Files 步骤上传**工具生成的 Word 文件**（.doc 或 .docx），无需签名。
- [研究数据包](03_Research_Data/Research_Data.zip) 含测量、标定、逐工况和逐种子结果、图表数据与复核脚本。正文数据声明指向[公开数据集](https://github.com/kfckkkvivo648/MBA-RL-Battery-Charging-Data)，本包还包含补充表的实验记录。解压后在数据包根目录运行 `python -B verify.py`。
- [作者核对清单](04_Author_Review/Author_Checks_zh.md) 仅供作者使用，不作为附件上传。请分项选择稿件和附件，避免把整个目录传给期刊。

## Supplementary material

Discharge measurements and fitted cell parameters, test conditions, checkpoint selection, seed-level charging results, paired comparisons, component tests, safety screening and robustness across operating conditions and pack sizes at a 90% SOC target.

## Research data

Measured voltage and temperature, fitted cell parameters, training and evaluation records, and a Python script for checking the reported statistics. The [public dataset](https://github.com/kfckkkvivo648/MBA-RL-Battery-Charging-Data/tree/b44e6b7882b99afe058dbe299d38b21bacd217a1) also includes the charging examples in Section 4.2.
