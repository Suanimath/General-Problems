# 第二题高通量与抗扰度支路恢复清单

本分支在系统盘余量约 2,505 MiB 时停止所有计算，未留运行队列，未持有 GPU 锁。最后一个未完成作业是 [x4verticesU](runs/x4verticesU.log)。本清单记录将来恢复后的操作，当前未启动。以下命令沿用 [x4_results.md](x4_results.md) 中的 x4_guarded_python 和 x4_guarded_gpu 函数，工作目录为本目录。

## 现有结果可以直接使用

| 用途 | 已通过原版的文件 | v2.1.0 分数 | 独立 512 | 最低瞳平均体透射率 |
|---|---|---:|---:|---:|
| 灰绿，两个网格均低于 0.00295 | [x4fern](models/x4fern.optiland.json) | 0.002940457997476186 | 0.002949884924 | 46.10% |
| 单灰，至少 60% | [x4sunbeam](models/x4sunbeam.optiland.json) | 0.0029501494433475522 | 0.002959612179 | 61.59% |
| 单灰，至少 65% | [x4pulse](models/x4pulse.optiland.json) | 0.002951132048366679 | 0.002960607895 | 66.15% |
| 单灰，保留抗扰余量 | [x4canopy](models/x4canopy.optiland.json) | 0.002993793303435739 | 0.003003392063 | 66.17% |

[19 份正式结果](runs/x4_spherical_confirmations.csv)均保留原始 SHA-256、独立 MTF、光学及适用的几何诊断。x4sunbeam 已在内存恢复后重试成功，无需再判分。x4canopy 已完成 [512 个留出样本](runs/x4canopy_holdout.json)、[2,048 个独立扰乱样本](runs/x4canopy_replicate.json)和 [24 个不利方向](runs/x4canopy_box.json)的几何与光线诊断。其[全误差盒有理数证明](runs/x4canopy_proof.json)只覆盖同轴机械和近轴 EFL、F 数。全盒真实成像质量、畸变或无渐晕均未获证。

## 再启动前

1. 保留 [guard.py](../Optiland-Doublet/guard.py) 的原阈值和共用 GPU 锁。磁盘余量不足 2,816 MiB 会暂停，低于 2,048 MiB 会终止。先确认可用空间稳定恢复，避免启动后反复暂停。
2. 一次只运行一个低优先级 CPU 作业，固定 22 号核和单线程。对正式评测，另等 MemAvailable 稳定超过 9 GiB。CUDA 作业禁用 TF32、使用 FP64、目标占空比 0.15、每次 58 秒监控预算。监测温度及其他进程压力。
3. 不重复运行完成的材料筛查或正式判分。续算使用新的日志标签、输出标签和现有冻结文件。若资源再次不足，保持断点，不降低任何光学要求或资源阈值。

## 1　完成逐点 GPU 复核

[输入](models/x4gpuPanel.npz)含两套处方各一个名义状态和 2,048 个固定的曲率、轴向步长与光阑半径扰动状态，未补偿焦面。使用 [x4stressgpu.py](x4stressgpu.py)，行号为左闭右开。原始目标终点与实际终点不同，务必按实际保存的 end 续算。

| 已有批次 | 请求行 | 实际保存行 | 说明 |
|---|---|---|---|
| [x4gpA](runs/x4gpA_cuda.npz) | [0,384) | [0,384) | 含 x4canopy 名义状态 |
| [x4gpC](runs/x4gpC_cuda.npz) | [384,801) | [384,795) | 继续从 795 开始 |
| [x4gpB](runs/x4gpB_cuda.npz) | [2049,2433) | [2049,2433) | 含 x4haven2 名义状态 |
| [x4gpD](runs/x4gpD_cuda.npz) | [2433,2844) | [2433,2713) | 继续从 2713 开始 |

已保存 1,459 行，另有 2,639 行待核。现有 A–D 不足以提供全组对照。后续建议优先各完成 1,024 个扰动，再补全其余样本。每个作业单独获取锁并释放，核对落盘后再推进。以下为下一对作业示例。

```bash
x4_guarded_gpu x4gpERun x4stressgpu.py x4gpuPanel x4gpE 256 795 1025 4
x4_guarded_gpu x4gpFRun x4stressgpu.py x4gpuPanel x4gpF 256 2713 3074 4
```

若 F 在 3074 前结束，使用新标签 x4gpF2，从 F 的 end 补到 3074，汇总时将 F2 列入。脚本在新批次内约每 6 秒保存一次完成行。后续按同一办法处理下表。

| 批次 | x4canopy | 批次 | x4haven2 |
|---|---|---|---|
| G | [1025,1281) | H | [3074,3330) |
| I | [1281,1537) | J | [3330,3586) |
| K | [1537,1793) | L | [3586,3842) |
| M | [1793,2049) | N | [3842,4098) |

另补 x4canopy 的 512 网格名义点。x4haven2、x4pulse、x4sunbeam、x4fern 的 256 和 512 名义点已见[独立 GPU 核验表](runs/x4direct_cudacheck.csv)。完整样本汇总时核对每套处方的所有 2,048 行索引和通过状态，显式报告无效行，不把有失效的样本当作通过。若全部通过，再运行配对差和偶、奇分量的统计脚本。前两条汇总脚本针对全组尚未执行，一旦出现失败，保留原始记录并检查原因。

```bash
x4_guarded_gpu x4gpORun x4stressgpu.py x4gpuPanel x4gpO 512 0 1 1
x4_guarded_python x4gpCheck x4stresscompare.py x4robustness x4pairReal x4gpA x4gpB x4gpC x4gpD x4gpE x4gpF x4gpG x4gpH x4gpI x4gpJ x4gpK x4gpL x4gpM x4gpN x4gpO
x4_guarded_python x4gpDiff x4paired.py x4robustness x4distribution x4canopy x4haven2
```

## 2　补做真实目录顶点处的离散联合优化

[x4elasticK](models/x4elasticK.npz) 与 [x4elasticJ](models/x4elasticJ.npz) 是已落盘的松弛起点，尚不能直接导出。第 1、6、7 片已接近真实材料凸包顶点，需把相应吸收也切换到真实目录，再优化其余五片。U 的首阶段未形成可复用文件，须从 K 重新开始。V 尚未开始。按先 U 后 V 执行。入口 [x4vertices.py](x4vertices.py) 的后续步骤尚待实机测试，生成的 Chart 文件仅初始化，禁止当作物理处方。

```bash
x4_guarded_python x4verticesURetry x4vertices.py x4elasticK,x4fiveU,16,.60,127,42578,full,fast
x4_guarded_gpu x4fiveU01 x4fivegpu.py x4fiveU 0 6 5000 12500
x4_guarded_python x4fivePostU x4five.py finish x4fiveU x4fiveUA 500 32 4
x4_guarded_python x4fiveDiagU x4five.py diagnostic x4fiveU
x4_guarded_python x4verticesV x4vertices.py x4elasticJ,x4fiveV,17,.65,124,42568,tight,fast
x4_guarded_gpu x4fiveV01 x4fivegpu.py x4fiveV 0 4 5000 12500
x4_guarded_python x4fivePostV x4five.py finish x4fiveV x4fiveVA 500 32 4
x4_guarded_python x4fiveDiagV x4five.py diagnostic x4fiveV
```

以材质簇、几何步幅、透射和受约束近似损失筛选互异提案。经 x4bridge.py 跟踪至真实端点、x4actual.py 非压缩复算、x4focal.py 重解焦距与几何后，以 x4twins.py 复核两网格。只有通过真实通光、球冠、RMS 收敛、畸变和官方判分的 JSON 才能加入结果表。灰绿组合的后续材料搜索由主支路独立进行，本清单只安排单灰。

## 3　补齐结果索引和报告

截至暂停，[x4index.py](x4index.py) 已生成 19 份合格处方的索引。仅在新增汇总文件或新合格处方后重建，并按实际标签增补。下行保留现有名单。

```bash
x4_guarded_python x4indexK x4index.py x4fern x4sunbeam x4pulse x4laser x4neon x4silver x4canopy x4solar x4zircon x4lumen x4haven x4delta x4prism x4haven2 x4brook x4horizon x4nova x4aurora x4robust
```
