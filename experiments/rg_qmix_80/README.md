# RG-QMIX 三电芯充电与均衡实验

[完整对比工作簿](E3_all_80.xlsx) · [各方法均值](均值.csv) · [逐种子指标](逐种子指标.csv) · [456 条工况明细](工况明细.csv) · [五种子对照报告](all_seeds/multi/summary/report.html)

本目录保存 80% SOC 任务的仿真结果。7 种学习方法各用 5 个种子，每个种子测试相同的 12 个未见工况。3 种固定规则各评估 12 次，共 456 条轨迹。工作簿的“原90%明细”页保留了原实验结果。

## 如何理解结果

| 方法 | 停充时间分（秒） | 累计不均衡（SOC·秒） | 完成率 |
| --- | ---: | ---: | ---: |
| RG-QMIX | 2010.00 ± 153.80 | 145.99 ± 18.07 | 100% |
| MBA-RL | 2653.50 ± 914.71 | 204.67 ± 57.01 | 100% |

表中先对每个种子的 12 个工况取平均，再计算 5 个种子的均值和样本标准差。每芯达到 80%、三芯 SOC 总体标准差不超过 0.02 且零电流保持 270 秒仍满足目标与约束，才记为成功。每 90 秒判断是否停充，失败计 5400 秒。时间分与不均衡积分均排除保持期。

RG-QMIX 按 80% 目标训练。其他方法使用原 90% 任务的执行电流，按 80% 条件截取并回放。训练目标不同，性能差异不能单独归因于算法结构。该结果来自标称 SPMe 仿真，尚未做实物验证。

## 权重与数据

| 种子 | 选中步数 | 模型 | 训练记录、验证集、测试轨迹与回放结果 |
| ---: | ---: | --- | --- |
| 7 | 1018 | [model.pt](all_seeds/rg7/model.pt) | [rg7](all_seeds/rg7/) |
| 17 | 1025 | [model.pt](all_seeds/multi/rg17/model.pt) | [rg17](all_seeds/multi/rg17/) |
| 27 | 1030 | [model.pt](all_seeds/multi/rg27/model.pt) | [rg27](all_seeds/multi/rg27/) |
| 37 | 1020 | [model.pt](all_seeds/multi/rg37/model.pt) | [rg37](all_seeds/multi/rg37/) |
| 47 | 2500 | [model.pt](all_seeds/multi/rg47/model.pt) | [rg47](all_seeds/multi/rg47/) |

每个目录还包含三个候选检查点。选模使用单独的四组验证工况。查看 [模型 SHA-256 与训练统计](all_seeds/multi/summary/training.csv)、[60 组配对数据](all_seeds/multi/summary/paired.csv)、[回放核验](all_seeds/multi/summary/checks.csv) 或 [算法及环境说明](all_seeds/reproduce.md)。

原始 E3 数据来自本仓库提交 `b4910ffdbe97e4e77e8ac668f4abde68e822079c` 下的 `revision_results/experiment_3_gpu_parallel_2500_5seeds_90s/20260922_185259_914157`。本目录的 `cross.json` 保存各条轨迹的请求电流、执行电流、决策点状态与区间时长，`cross_results.json` 保存回放结果。`others7/episode_metrics.csv` 包含原 E3 各种子与规则方法的指标。

## 校验与复核

在本目录运行 `sha256sum -c SHA256SUMS` 可校验归档文件。复算命令会更新输出文件，建议在副本中执行。前两条 Python 命令仅需标准库，工作簿导出另需 `openpyxl`。

```bash
cd all_seeds
python aggregate80.py
python make_five_report.py
cd ..
python crossbook.py
```

如需从电流序列重新做物理回放，配置好 [仿真环境](all_seeds/reproduce.md) 后在本目录创建空的 `crossout` 目录。以 `PYTHONPATH=all_seeds:all_seeds/ref` 运行 `python crosscheck.py N`，其中 N 依次取 0 至 5。每个任务输出 76 条记录。原始结果已保留，可直接读取，无需重新训练。
