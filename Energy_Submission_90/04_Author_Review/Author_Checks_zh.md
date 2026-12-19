# 作者核对清单

本清单仅供作者核对。稿件为 **Multi-Balancing-Agent Reinforcement Learning for Charging Control of Lithium-ion Batteries**。

## 投稿前由作者办理

1. 全体作者已确认无需要披露的利益冲突。正文和单独的 Word 文件均已写入英文声明。请通讯作者用自己的邮箱登录 [Elsevier 声明工具](https://declarations.elsevier.com/)，选择 “I have nothing to declare”，保存并上传系统生成的 Word 文件。当前附件是英文稿，尚未通过该系统签发。
2. 研究数据已有 [GitHub 固定版本链接](https://github.com/Li-XuanYi/RL-for-charging/blob/9212171ca05aaabe9e6c691d5e1bc318cc4b5164/Energy_Submission_90/03_Research_Data/Research_Data.zip)，正文同时链接 [实验脚本与原始归档](https://github.com/Li-XuanYi/RL-for-charging/tree/0456b9be7a4686b70dc4b6b49d3e9b1ae47051fa/experiments/charging90)。根据 [Energy 的 Option C 指引](https://www.sciencedirect.com/journal/energy/publish/guide-for-authors)，请在适合本研究的数据仓库存放数据并填写数据集链接。若另行获得 DOI 或其他持久标识符，请同步更新正文、数据引用和投稿表单，再生成源码包及 PDF。本次没有代为向外部数据仓库登记。
3. 通讯作者为 Bing-Chuan Wang，Xuanyi Li 和 Zihao Zheng 共同第一。请确认投稿系统中的姓名、单位、作者顺序、邮箱和 CRediT 分工与正式稿一致。已确认未获专项资助、原创、未发表、没有同时在他刊审理且全体作者同意投稿。
4. 正文已披露 OpenAI Codex 用于英文编辑、方法和结果表述、稿件与补充材料准备。请全体作者审阅最终内容，确认工具及使用范围与实际情况一致。

## 实验对应关系

- 表 3、图 4–5 及表 S1–S2 对应实测放电数据和拟合记录。电芯 1 有 2,982 个测量点，其中 2,981 个可与预测配对。1 s 采样间隔和 5 A 放电电流在稿件中按拟合假设处理。
- 表 4 和表 S4 列出两组策略按验证集选出的训练步数和完整训练期间的反事实样本数。10 次训练共 120 条测试记录通过原实验独立回放。原始权重和逐秒充电轨迹保留在实验服务器。
- 表 5、表 S5–S6 的主比较含 6 种学习控制器，每种 5 个种子 × 12 个工况。MBA-RL 的平均充电时间为 2229.0 s，累计 SOC 不均衡量为 151.19 SOC·s。相对 Base QMIX 分别减少 17.49% 和 26.40%。保留失败回合，时间评分为 5400 s。
- 图 6 与表 S7 按最低初始 SOC 排列相同的 12 组工况。表 6、图 7 和表 S9 区分共享参考、反事实排序及三项 Base QMIX 组件消融。增加排序后，相对仅使用参考的版本，平均时间评分和累计不均衡量分别降低 19.28% 和 23.37%。
- 表 S8、S10、S11 仅涉及 Base QMIX。12 电芯完整种子为 29/36，计入额外 11 次测试后为 34/47。两组有重叠。
- [完整比较归档](https://github.com/Li-XuanYi/RL-for-charging/tree/0456b9be7a4686b70dc4b6b49d3e9b1ae47051fa/experiments/charging90/archive) 另含正文比较范围以外的控制器。正文、投稿信和 Highlights 的提升幅度均指向具体对照，不应扩大为相对所有方法的优势。

## 文件复核

主稿 10 页，7 幅图、6 张表和 29 条参考文献。源码包解压后独立编译，提取文字与主稿一致。模板在标题页产生行宽和空锚点提示，渲染检查未见遮挡。投稿信按约 5,900 词填写。估算以参考文献前的可提取内容为基础，含表格、题注和可识别的图中文字，剔除页眉页脚、合并行末断词后约 5,870 个含字母或数字的词项。公式和图片中的文字使估计存在误差。

研究数据包内附 SHA256SUMS 和 verify.py。用 Python 3.9 或更高版本运行复核脚本即可核对校验值、拟合误差、各组统计量和图表数据。此脚本复算已记录的结果，不执行训练或物理仿真。
