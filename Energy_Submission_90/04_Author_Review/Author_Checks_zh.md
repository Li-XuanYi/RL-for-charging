# 作者核对清单

本清单仅供作者核对。稿件为 **Multi-Balancing-Agent Reinforcement Learning for Charging Control of Lithium-ion Batteries**。

## 投稿前由作者办理

1. 全体作者已确认无需要披露的利益冲突。[英文声明核对稿](../02_Submission/Declaration_of_Competing_Interests.docx) 供作者留存核对。请通讯作者用邮箱一次性验证码登录 [Elsevier 声明工具](https://declarations.elsevier.com/)，选择 “I have nothing to declare” 并下载工具生成的 Word 文件。投稿时在 Attach/Upload Files 步骤上传该导出件（.doc 或 .docx），无需签名。
2. 正文第 8 页的数据声明已链接至 [GitHub 公开数据集](https://github.com/kfckkkvivo648/MBA-RL-Battery-Charging-Data)，本次核对使用[固定版本](https://github.com/kfckkkvivo648/MBA-RL-Battery-Charging-Data/tree/b44e6b7882b99afe058dbe299d38b21bacd217a1)。投稿系统中请填写数据集链接。补充表的额外实验记录见[研究数据包](../03_Research_Data/Research_Data.zip)。若后续取得 DOI，请同步更新正文和投稿系统。
3. 通讯作者为 Bing-Chuan Wang，Xuanyi Li 和 Zihao Zheng 共同第一。请确认投稿系统中的姓名、单位、作者顺序、邮箱和 CRediT 分工与正式稿一致。已确认未获专项资助、原创、未发表、没有同时在他刊审理且全体作者同意投稿。
4. 正文已披露 OpenAI Codex 用于英文编辑、方法和结果表述、稿件与补充材料准备。请全体作者审阅最终内容，确认工具及使用范围与实际情况一致。

## 实验对应关系

- 表 3、图 4–5 及表 S1–S2 对应实测放电数据和拟合记录。电芯 1 有 2,982 个测量点，其中 2,981 个可与预测配对。1 s 采样间隔和 5 A 放电电流在稿件中按拟合假设处理。
- 表 S4 列出两组策略按验证集选出的训练步数和完整训练期间的反事实样本数。10 次训练共 120 条测试记录通过原实验独立回放。原始权重和逐秒充电轨迹保留在实验服务器。
- 表 4、表 S5–S6 的主比较含 6 种学习控制器，每种 5 个种子 × 12 个工况。MBA-RL 的平均充电时间为 2229.0 s，累计 SOC 不均衡量为 151.19 SOC·s。相对 Base QMIX 分别减少 17.49% 和 26.40%。保留失败回合，时间评分为 5400 s。
- 表 S7 按最低初始 SOC 对表 S3 的 12 组工况排序。表 5 列出逐步加入共享参考和反事实排序的结果。图 6 和表 S9 还包括三项 Base QMIX 组件消融。增加排序后，相对仅使用参考的版本，平均时间评分和累计不均衡量分别降低 19.28% 和 23.37%。
- 表 S8、S10、S11 仅涉及 Base QMIX。12 电芯完整种子为 29/36，计入额外 11 次测试后为 34/47。两组有重叠。
- 主对比的范围为表 4 所列的六种学习控制器。其他探索性对照已单独归档。摘要、投稿信和 Highlights 中的 17.49% 和 26.40% 均以 Base QMIX 为对照。

## 文件复核

主稿 9 页，6 幅图、5 张表和 29 条参考文献。平铺源码包独立编译后与根目录主稿的提取文本一致。补充材料共 5 页，含表 S1–S11。

**投稿信按约 4,850 词填写，估计比下限少 150 词。** [Energy 作者指南](https://www.sciencedirect.com/journal/energy/publish/guide-for-authors) 对 Full Length Article 的要求为 5,000–7,000 词，含正文、表、图和附录，排除参考文献、致谢及补充材料。请在定稿后按同一口径复核并同步投稿信。

本次以 PDF 参考文献前的文字为基础，剔除页眉页脚、合并跨行断词，将数据网址计为一项。按空格分隔并去掉纯符号后共约 4,640 个含字母或数字的词项，包括表格、题注、公式中的可提取内容和图 2、图 6 的文字。另计图 1、3、4、5 的标注、图例和坐标轴文字及刻度，分别为 46、14、39、111 项。公式和图中标记的切分会使不同工具的统计值有差异。

研究数据包内附 SHA256SUMS 和 verify.py。用 Python 3.9 或更高版本运行复核脚本即可核对校验值、拟合误差、各组统计量和图表数据。此脚本复算已记录的结果，不执行训练或物理仿真。
