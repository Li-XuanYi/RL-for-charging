# 投稿前作者核对清单

本页供作者内部核对，不随稿提交。当前稿件采用本地 Tomato 的 74ba1fd 为编辑起点，支撑实验另从本地 main 的 b194bb4 只读提取。图 2 和图 7 分别采用协作者在 64092e8 和 3c38616 中提交的矢量图。控制模型使用的三组参数向量经逐项核对一致。

## 应先处理的图表和实验问题

- **图 2** 已采用新版矢量图，标明进度参考、四维局部输入、安全筛选和反事实训练分支。图中局部变量为示意，实际归一化和输入顺序见式 (9)–(11)。
- **图 7** 及第 4.2.3 节采用 80% SOC 评估结果。虚线为 Base QMIX，三个变体各移除一个组件，绿色条为完整 MBA-RL。图 7 数据见研究数据包的 `04_Figure_7_80/`，补充表 S9 单列 90% SOC 评估结果。
- **图 6 和表 4** 同为 90% SOC 案例，表 4 报告轨迹末端的 SOC。未在存档找到对应的逐秒曲线，数据包仅提供这六组起止值。
- **表 3 和图 5** 保留原稿数值及图件。电压 RMSE 原表依次为 0.026、0.035、0.029 V，控制模型拟合记录为 0.02066、0.02357、0.02259 V。温度 RMSE 原表依次为 0.068、0.091、0.093 °C，存档为 0.40759、0.34228、0.41370 °C。请核对拟合参数、采样区间、放电工况及统计脚本。核对前勿将两套拟合误差认作同一结果。数据包的 01_Cells 分开保存了 table3_reported.csv 和 control_fit_summary.csv。1 s 采样间隔和 5 A 放电电流为标定假设，待核原始仪器记录。
- **表 5 和表 6** 原始实验的 RG-QMIX 对应本文 MBA-RL，原始 MBA-RL 对应本文 Base QMIX。MBA-RL 在 80% 目标下训练，其余六种学习基线按 90% 实验的执行电流回放。正文和投稿信已交代。表 6 是逐种子比较，两个新增模块的独立贡献尚需单独消融。主表展示学习方法。补充表 S7 单列三种固定规则，其中 SOC Rule 为 1657.5 s 和 99.56 SOC·s，优于 MBA-RL 的 2010 s 和 145.99 SOC·s。摘要和结论均限定七种学习方法的范围。
- **12 电芯** 正文 80.6% 取自 3 个完整种子，29/36。计入种子 47 的 11 个已有样本后为 34/47，约 72.3%。缺少种子 7，补充表 S11 同时给出两种口径。后续若补齐请同步更新正文和附件。

## 作者确认

通讯作者沿用 Bing-Chuan Wang，邮箱为 bingcwang@csu.edu.cn。前两位作者同等贡献。下面的 CRediT 角色是按署名顺序拟写的初稿，已写入 main.tex，需所有作者确认实际分工。

- **Xuanyi Li**　Conceptualization, Methodology, Software, Formal analysis, Writing – original draft.
- **Zihao Zheng**　Methodology, Software, Investigation, Data curation, Visualization, Writing – original draft.
- **Tao Kuang**　Investigation, Validation, Data curation, Writing – review & editing.
- **Bing-Chuan Wang**　Conceptualization, Supervision, Project administration, Writing – review & editing.
- **Biao Luo**　Methodology, Supervision, Writing – review & editing.
- **Zhongmei Li**　Resources, Validation, Writing – review & editing.

- **经费** 已按无专项基金写入 Funding，无基金编号或资助方。
- **利益冲突** 是否存在利益冲突尚未确认。各作者确认后再通过 [Elsevier 声明工具](https://declarations.elsevier.com/) 生成正式 Word 文件并单独上传。只有全部作者确认无利益冲突时才选 “I have nothing to declare”。无基金资助本身不能确认这一项。
- **AI 使用声明** 稿末已写明使用 OpenAI Codex 辅助英文、方法和结果表述及材料准备。请作者实际审阅修改后的正文和补充材料，并确认披露的工具和用途覆盖真实使用情况。
- **数据可用性** 目前文稿只描述数据包内容。按 [Energy 的研究数据要求](https://www.sciencedirect.com/journal/energy/publish/guide-for-authors) 核对后存入合适的数据仓库，取得可用链接，补进正文、数据引用和投稿表单。若确实无法共享，按实际原因说明。未创建或代填仓库 DOI。

## 稿件检查记录

主稿与扁平源码包均经独立编译，两份 PDF 可提取文本一致，未发现未解析的引用。6 张表原数值、24 个公式均保留。18 个图件输入含新版图 2 和图 7。参考文献条目集合仍为 41 篇。模板在标题页生成时仍有旧版已有的 overfull 和空锚点提示，逐页查看未发现可见遮挡或文字越界。

主稿摘要按空白分词共 226 词，关键词 4 个，Highlights 每条含空格不超过 85 个字符。投稿信暂按约 6300 词填写。估算取 PDF 参考文献之前的可提取文字，去除页眉页脚并合并断词，计入表、题注和含字母或数字的数学项，未识别图片内的栅格文字。换图改表后应复核字数。期刊全文研究论文的范围为 5000–7000 词，参考文献、致谢和补充材料不计入。

新建的三份 Word 文档已用 Microsoft Word 导出检查，共 7 页。研究数据覆盖 456 条 80% 工况记录和 11901 个充电控制区间，含失败样本。复核脚本读取现有记录计算统计量，本轮没有重新训练策略或运行物理仿真。
