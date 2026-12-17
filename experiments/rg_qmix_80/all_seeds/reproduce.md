# 80% 充电与均衡对照

本次只训练 RG-QMIX，随机种子为 7。以下命令从实验目录 `all_seeds` 运行。

## 数据来源与限制

- 基线来自 `Li-XuanYi/RL-for-charging` 的 `main` 提交 `b4910ffdbe97e4e77e8ac668f4abde68e822079c`，目录为 `revision_results/experiment_3_gpu_parallel_2500_5seeds_90s/20260922_185259_914157/qmix/seed_7/test`。只评估 E3_test_000 至 E3_test_011，未纳入熟悉的 A/B 两组。
- MBA-RL 使用已有的 90% 训练策略。读取其执行电流，在 90 秒决策点首次满足三芯最低 SOC 达到 0.80 且 SOC 总体标准差不超过 0.02 时停充。8 例沿用原有保持轨迹，另 4 例从初始状态完整重放前缀并追加零流保持。原始轨迹散列和前缀误差见 `mba80/replay_audit.csv`。
- 两套策略采用相同测试阈值、SPMe 拟合参数与工况。训练目标不同，单种子差值只说明这两套现成策略在指定任务上的表现。它无法分离训练目标、额外观测和排序损失的各自贡献。
- 均衡与达到 80% 的首次时刻按 1 Hz 记录，停充时间按 90 秒控制周期计算。全程遵守 SOC 上限 0.95、电压上限 4.2 V 和温度上限 309 K，且后续 270 秒保持期持续达标才算成功。失败按 5400 秒计分。积分按记录到的充电段做梯形积分，时间分和积分都排除保持期。

## 改进内容

1. `physics80.py` 用 E3 拟合的 SPMe，沿用原网格、容差、环境温度与候选电流后接 90 秒零电流的筛查。当前任务只含标称工况，执行对象和预测器的初态、参数与执行历史相同，故复用已筛查的首段解。对每个电芯求安全可达的最大下一步 SOC，取其中最小值，再用 0.80 封顶，记为 p。充电电流非负，因此当前 SOC 已大于 p 的电芯不能再降低 p，执行前仍逐芯筛查电流。各智能体新增一个局部特征 SOCᵢ − p。部署需要安全层广播 p。
2. `run80.py` 不变更共享奖励。前 250 步后，每步以 10% 概率尝试从同一电化学状态只替换一芯的执行动作，优先选取预测下一 SOC 靠近 [p, p+0.04] 且与原执行电流不同的可行动作。候选改变后重算团队奖励、终止条件和下一时刻的共同参考。该区间用于选择训练样本，推理时无额外硬性区间约束。
3. `learner80.py` 以实际动作与候选动作的团队 Bellman 目标差监督该芯局部 Q 排序。差值停止梯度，忽略绝对值不超过 0.0001 的样本，按绝对值加权且权重上限为 10。总损失为团队 TD 均方误差加 0.1 倍加权排序损失。请求动作标记 Q，执行动作进入下一步历史。在线网络、优化器和回放在 CUDA 0，目标网络与两分支的 Bellman 计算在 CUDA 1，SPMe 在 CPU。
4. 训练包含 2500 次整包决策，每 50 步分配一次序列批更新，至少积累 5 个回合后执行。回放容量 800 回合，批大小最大 32，目标网络每 50 回合同步。对跨过 1000、2000 步的回合末和 2500 步三个检查点，用 4 个单独验证工况按完成数、约束满足数和时间分的顺序选取权重。正式测试仅对选定模型执行。

## 复核

请先激活实验所用的 Python 环境。脚本依赖 Python 3.10、PyTorch 2.6.0+cu124、NumPy 1.26.4、PyBaMM 25.4.2、CasADi 3.6.7 与 pybammsolvers 0.3.3。原服务器通过 `py25` 加载专用依赖。该环境未随数据归档，复现时也可以将依赖直接装入独立环境。

```bash
export PYTHONPATH="$PWD/py25:$PWD/ref" PYBAMM_DISABLE_TELEMETRY=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v test_learner80 test_report80
python -u physics80.py
python -u baseline80.py e3/qmix/seed_7/test mba80_copy --workers 1
python -u audit80.py rg7 --workers 1
python report80.py rg7 --baseline mba80
python compare80.py mba80 rg7
```

如需复现训练，`bash task.sh rg7_copy` 使用新目录，只训练改进版。独立推理可用 `python run80.py rg7 evaluate` 重新验证并评估现有三个检查点，输出会更新该目录。回放脚本只检验已执行电流的物理结果，不重新优化策略。
