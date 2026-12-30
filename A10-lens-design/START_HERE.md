# Optiland 三题换机接手 · 2026-12-30

**先跑一次 `paired1`。** 在新的 GPU 进程复查第二题的微小改善，然后做第一、三题的双位置换料对照，最后检查第二题的材料与几何响应。旧机的 3033 在调度前已取消，没有待恢复的计算进程。无需从历史 CPU 试验重跑。旧的 Windows/RESTORE 接手页是另一条研究线。

## 1. 从哪份处方出发

分数越小越好。表中链接都指向本分支。官网列是曾提交的显示值，不能用来判断当前排名。保留所有原处方，不自动提交。

| 任务 | 基线文件 | 本地分数 | 官网历史显示 | 证据 |
|---|---|---:|---:|---|
| 六片 RMS | [f4n5](Optiland-RMS/round3/models/f4n5.optiland.json) | 0.00004236011072940581 | 0.0000423601 | [v2.1.0 合格](Optiland-RMS/round3/models/f4n5.report.json) |
| 广角 MTF | [w6blank2](Optiland-WideAngle/models/w6blank2.optiland.json) | 0.0028461636840455573 | 0.0028461637 | [独立 GPU 复算](optics_lab/results/j3030/anchor.disk.json) |
| 消色差双片 | [d5_bestApex](Optiland-Doublet/models/d5_bestApex.optiland.json) | 0.004300572892958893 | 0.0043005729 | [v2.1.0 合格](Optiland-Doublet/models/d5_bestApex.report.json) |

第二题另有[待复核的 contact 处方](optics_lab/results/j3030/w6lab_contact.optiland.json)。[GPU 报告](optics_lab/results/j3030/contact.disk.json)给出 256 网格 0.0028461561348649494 和 512 网格 0.002855222231812245，旧 512 为 0.0028552296016591946。两项都略降，最小非光阑径向余量由 17.414 nm 降到 2.543 nm。没有官方合格结论，没有制造容差保证，尚未替换已提交基线。目标仍为低于 0.0028。详见[原始结果与失败记录](optics_lab/RESULTS.md)。

## 2. 换机准备

使用 Linux x86_64、Python 3.12、单张 NVIDIA GPU，驱动支持 CUDA 12.9。原机为 RTX PRO 4500 Blackwell，驱动 580.178.04，CuPy 14.3.0。CUDA FP64，禁用 TF32。主机仅调度、读写和监控。保持 CPU 光学计算禁用。不要用 CPU 官方评分器代替 GPU 复算。GPU 结果单列。

```bash
git clone --depth 1 --single-branch --branch codex/optiland-research-20261228 https://github.com/Suanimath/General-Problems.git
cd General-Problems/A10-lens-design
bash optics_lab/resume.sh check
```

上一步只检查核心输入、处方、目录与历史报告的 SHA-256，无需 GPU。以下命令均从 A10-lens-design 运行。

**先检查调度环境。** 旧机使用 GPUQ 2.0.0，属于外部调度服务，仓库不附带安装好的服务。需要支持 `gpuq resources`、`submit --device gpu --sm` 和 GPUQ 作业环境变量。若新机没有 GPUQ，可从旧机复制用户级安装源目录 `~/.local/share/gpuq/` 到新机独立暂存目录，检查其中的 install.sh、配置与 systemd 单元，按新机容量部署。不要复制原机运行状态或登录凭据。没有受管队列时先完成离线核对，不伪造作业变量。原生 Windows、macOS 和没有传感器的 WSL 不能直接使用此 Linux 保护入口。

<details>
<summary>新机没有 GPUQ 时如何迁移</summary>

以下仅适用于有权限访问旧机、且新机也采用 Linux systemd 用户服务和 NVIDIA MPS 的情况。只带安装源，不带队列、历史数据库或授权信息。在新机把 OLD_HOST 改成有权访问的 SSH 主机名。先审阅配置，尤其是 CPU 核数、内存、显卡和服务路径。安装脚本会构建本机组件并启用该用户的服务，已有服务时请勿重复安装。

```bash
OLD_HOST=your-ssh-host
stage=$(mktemp -d)
scp -r "$OLD_HOST:.local/share/gpuq" "$stage/"
cd "$stage/gpuq"
cat config.toml install.sh
# 确认配置适配本机，已安装 make、C 编译器、Python、NVIDIA 驱动及 MPS 后
make -C native -B all
bash install.sh
export PATH="$HOME/.local/bin:$PATH"
gpuq doctor
# 回到克隆仓库的 A10-lens-design 目录继续
```

</details>

```bash
gpuq --version
gpuq resources
nvidia-smi
df -h . "/run/user/$(id -u)"
grep -H -E '^(coretemp|k10temp)$' /sys/class/hwmon/*/name
export O6_ENV="$HOME/.venvs/optiland-cu12"
python3.12 -m venv "$O6_ENV"
"$O6_ENV/bin/python" -m pip install -r optics_lab/requirements-cu12.txt
"$O6_ENV/bin/python" -m pip check
```

每次新开 shell 重新 export O6_ENV。环境清单按原机版本整理，额外加入 cuBLAS 以避免 3007 的动态库缺失。下载依赖和编译缓存另留足磁盘。需要 NVML 可读、GPU 0 对应受管卡、CPU 温度传感器及独立的用户运行时 tmpfs。启动门槛含可用主存至少 5.75 GiB、空闲显存至少 8192 MiB、输入盘至少 960 MiB、运行区至少 320 MiB，另有温度、功率和负载检查。即使队列接受也可能继续等。详见[保护程序](Optiland-Doublet/guard.py)。

## 3. 只提交一次并导出

```bash
bash optics_lab/resume.sh submit paired1
# 将下一行的数字改为新队列实际返回的 ID
JOB=12345
gpuq status "$JOB"
gpuq logs "$JOB"
gpuq wait "$JOB" --timeout 45
# 若仍在等待就继续查询原 ID。确认进程退出后再执行下行
bash optics_lab/resume.sh collect "$JOB"
```

每次只申请一张卡上的 20% SM、2 GiB 显存、768 MiB 主存和一个主机驱动核。目标占空比 8%。不要在 GPUQ 作业内再调用 submit。输出暂存在 `/run/user/<UID>/optics-lab-<ID>/{runs,models}`，**注销或重启前导出**。collect 复制到 `optics_lab/results/j<ID>/`，不覆盖旧目录。不同机器 ID 可能重复，冲突时将新结果另存带机器名的目录。元数据缺失时保留运行目录和日志，不按成功计。若只做一项，可将 paired1 改为 confirm、rms1、doublet1 或 wide1。wide1 会重做广角实验，confirm 只复核保存的处方。

## 4. 读完结果后做什么

1. 检查 metadata.json 的 completed、changed_sources、设备和精度，及每个 receipt_*.json。3007 在矩阵乘法缺库后中断，现用 CUDA 广播乘加。3030 写完数据后监控读取退出进程的 I/O 失败，队列记为失败。已修正监控退出处理，仍须独立复跑。原始报告保留旧机路径作为来源记录，运行时按仓库相对路径定位。
2. **广角**先看 confirmed.json。要求目录和处方哈希一致，两网格相对归档偏差均小于 1e-12，且均优于 blank2。若失败，先排查数据版本、精度、通光和余量。固定各色单色模长时仅调整颜色相位达不到 0.0028，后续优先改进单色像差和真实玻璃组合。见[条件下界](optics_lab/results/j3007/bound.json)、[活动约束和材料响应](Optiland-WideAngle/W6_MORSE.md)。
3. **第一题**看 rms_audit.json。六片的 15 对位置均参与，按相同几何预算比较色散距离与真实光线投影，关注蓝红像散方向反转。以前的松弛会漏掉小目录已知最优，先做穷举对照再启用剪枝。见[小目录实验](Optiland-RMS/round3/R6_SUFFIX.md)。
4. **第三题**看 doublet_audit.json。从 Apex 与 [BPH5 分支](Optiland-Doublet/models/d5_bphUpper.optiland.json)出发，比较两种光阑、两片同时换料、d 线 ABCD 补偿。分开报告可追迹率、可行率和固定像面误差。见[材料反解](Optiland-Doublet/D6_QUARTIC.md)。
5. 对一、三题核对固定传感器、三色、两档网格、机械边界和独立追迹。单色最佳焦移、筛选代理值及虚拟玻璃均不能当成成绩。保留失败候选及耗时。相同起点与预算下比较，跨设备用各自重跑的基线。产生新处方后用新目录保存处方、原始报告、哈希和运行条件，再更新本页。

工作台的 [spot_recheck.py](optics_lab/spot_recheck.py) 要求两档固定传感器评分分别与求解器相差小于 2e-11。只有两条路径的两档分数都优于旧分数 1e-13 以上才标记 beats_archive。此标记仍须结合可行性检查解读。参赛提交由用户完成。

[工作台说明](optics_lab/GUIDE.md) · [算法推导](optics_lab/DESIGN.md) · [对照设计](optics_lab/TRIAL.md) · [验收清单](optics_lab/REVIEW.md) · [前六轮记录](O6_PROGRESS.md) · [H7 先验实验](H7/README.md) · [更早的研究交接](neural-inverse-design/HANDOFF.md)
