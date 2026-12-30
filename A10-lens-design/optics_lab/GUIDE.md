# 光学计算与验证工作台

本工作台已开始进行 GPU 实验。见[原始记录和复核范围](RESULTS.md)及[本轮优化方法](TRIAL.md)。下表是接口约定，某一项通过实验不能代替全部回归检查。

工作台沿用 VQCC‑2 中有用的三条做法。先建立可替换的局部接口，再用另一条计算路径复核，最后保存能回到具体输入的证据。这里的物理量和内核为光学任务单独编写。

[命令入口](cli.py) · [推导及适用条件](DESIGN.md) · [以后的验收顺序](REVIEW.md)

## 根据问题选入口

| 想回答的问题 | 入口 | 先读哪个结果 |
|---|---|---|
| 第二题只改善色配准还有多少空间 | `budget` | `lower_worst_grid`、`upper_worst_grid`、`example_scores` |
| 广角候选的改善来自哪种颜色或哪对颜色 | `contrast` | `invariant_by_FdC`、`magnitude_FdC`、`interference_Fd_FC_dC` |
| 报告、目录和边缘光线是否对应同一份镜头 | `bind` | `lens_sha256`、`replay_error_mm`、`minimum_nonstop_margin_mm` |
| 玻璃段是否可以联合替换 | `swap`、`swap2` | `reasons`、`shortlist`、可选的 `shortlist.replay` |
| 哪个面影响焦距、后焦或场曲 | `abcd`、`response` | `cut_error`、`efl_FdC`、`response` |
| 知道入射直线或瞳面目标时，失败发生在哪一面 | `trace`、`aim` | `failure_surface_and_code`、`failed_during_aim`、`records` |
| 能否从解析几何排查镜片碰撞 | `clearance` | `witness_faces`、`witness_gap_mm`、`independent_box` |
| 第一题的方向焦差和第三题的几何、色差预算有多大 | `spot` | 每个网格的 `fixed_sensor`、`delta_terms_um2` |
| 把重新瞄准算进去，哪个参数对当前损失最敏感 | `levers` | `response.jacobian` 和 `response.checks` |
| 如何复用已读处方和 GPU 目录 | `batch` | `records`、`all_completed`、`cached_gpu_catalogs` |

## 运行约定

未来获得测试授权后，使用现有 [o6submit.sh](../o6submit.sh) 和 [o6host.py](../o6host.py) 的 GPUQ 保护入口。工作目录按 `A10-lens-design/Optiland-WideAngle` 解释。工具脚本参数为 `../optics_lab/cli.py --out runs/新文件名.json`，后面追加下表中的参数。先按项目要求核对资源、热保护和磁盘空间。脚本内部不排队，不创建后台任务。现有 `O6_STAGE=memory` 暂存器的脚本白名单不包含工作台，以上说明针对通常的磁盘工作目录。

光学运算、梯度、排序和数值核对走 CUDA FP64。主机负责输入、标签、形状、作业控制、文件摘要和输出。没有 CPU 光学回退。报告中的 `official` 固定为 `false`，与比赛原版 v2.1.0 的合格结论分开。所有工具都不提交处方，不改写原镜头。

表面编号从 0 开始，跳过物面，计入独立光阑。玻璃段编号取它的前表面。透镜后紧跟的空气在 `post_media` 中是 `null`。最后一个物理表面编号为 `n−1`，追迹和净空中的传感器编号为 `n`。长度默认 mm，曲率 mm⁻¹，折射率和吸收依次为 F、d、C，光斑误差另标 µm 或 µm²。

| 参数示意 | 用途 |
|---|---|
| `budget runs/w6audit_blank2_disk.json --target 0.0028 --shift-um 5 --side 64` | 有界平移的条件范围 |
| `contrast runs/w6audit_blank1_disk.json runs/w6audit_blank2_disk.json` | 旧、新两个密集审查的归因 |
| `bind models/w6blank2.optiland.json runs/新磁盘报告.json runs/新边缘报告.json` | 对读新版报告并重追见证光线 |
| `abcd wide models/w6blank2.optiland.json` | F/d/C 矩阵、焦距及切口残差 |
| `response wide models/w6blank2.optiland.json` | 近轴解析导数 |
| `swap wide models/w6blank2.optiland.json --slot 2 --keep 12` | 单段全目录预筛 |
| `swap2 wide models/w6blank2.optiland.json --slots 4 5 --compensate --keep 12 --replay 2` | 联换共享光阑面的两段，事后复核前两名 |
| `trace wide models/w6blank2.optiland.json rays.json --summary` | 由入射直线定位问题 |
| `aim wide models/w6blank2.optiland.json targets.json` | 由物方角度和物理瞳面目标反求直线 |
| `clearance wide models/w6blank2.optiland.json --show 8` | 名义半径下最接近的八对面 |
| `spot rms ../Optiland-RMS/round3/models/f4n1.optiland.json` | 五场光斑和蓝红方向焦差 |
| `levers doublet ../Optiland-Doublet/models/d5_bestApex.optiland.json` | 两个网格上 G 和 C 对各面的导数 |
| `levers wide models/w6blank2.optiland.json --report runs/新磁盘报告.json` | 只沿主光线配准通道求导 |
| `batch manifest.json` | 一个受保护的进程串行处理多条指令 |

示例中的新报告和输入文件需由相应流程提供。命令没有在这轮执行。`--replay` 默认是 0。

## 输入与限制

### 处方与目录

[读入器](optics.py) 接受归档 `.optiland.json`。对象在无穷远，物像空间为空气，只有共轴球面或平面、均匀介质、单一物理光阑、等权三谱线和相应题目的角度视场。平面半径的 `Infinity` 只作文件哨兵。实际光阑半径取处方直径的一半。`declared_radii` 单列名义口径，`clear_radii` 是追迹采用的半径，负一表示未知。未知面不裁光，不能据此判定全通光。

`wide` 同时需要 `glass.json` 和 `runs/bulk_power.json` 的已知吸收，`rms` 读取本题目录及 `runs/q4_catalog.json` 的增补，`doublet` 沿用 D6 的 `runs/r2_qualify.json` 冻结例外。其余禁用标签按各题 `excluded.json` 排除。只使用这套目录的三线数据，不解析供应商文件，不保证任意同名外部材料等价。

### 选材与复核

[筛选器](swap.py) 接受一个玻璃段或两个严格递增的玻璃段。双换时两段都要变化。`--keep` 在 1 至 64 之间。光谱完全一致的别名用字典序最前的标签代表。广角把三色体吸收也放进等价判据。`--bulk-weight` 为非负数，默认零，只能在广角使用非零值。它惩罚相对原处方的轴向光学厚度变化，不直接奖励更低吸收。轴向透射率没有包含斜光线行程、表面反射和孔径裁剪。

`--compensate` 在固定顶点下解两个外表面曲率，使 d 线的 A、C 不变。遇到奇异方程、非正 d 线焦距、其他谱线近无焦或已知口径超出球冠时会计入筛选原因。这里为计算方便采用的条件不构成对所有物理分支的排除。`delta_AB_FdC` 是传感器传递矩阵第一行的变化。`fixed_interaction_AB_FdC` 把双换与两次单换放到原几何上比较。

[候选复核](replay.py) 只在 `--replay K` 且 `1≤K≤min(8,keep)` 时启用。它先处理原镜头，再依次处理入围者。广角复用项目的 W6 光学内核，先看几何、通光和畸变，再做 256 与 512 的线性自相关。第一、三题对照两套几何光瞳，单列重叠、失光和未定义球冠。只对两边都有分数的项目计算增量。此路径使用内存中构造的行数据，未进行文件反读、独立边缘搜索或官方验收。

### 光线、净空与光斑

`trace` 的输入文件是形如 `[[0,0,0,0],[1,0,0,0]]` 的 JSON 数组。列为首顶点平面的 `x,y,dx/dz,dy/dz`。`aim` 使用 `[[0,0,0],[30,0,1]]` 一类的 `角度,u,v`，后两项是实际光阑半径归一化的圆盘坐标。每份最多 4096 行。完整记录的规模上限为 24 万条表面记录，较大输入使用 `--summary`。

`records` 的维度为输入、颜色、表面和列。`columns` 定义每列。状态 1 表示该步到达，0 表示未走到，负数表示第一次失败，见 `status_codes`。原始直线的光程以首顶点平面为零，瞄准模式补加入射平面波的相位原点。`replayed` 区分瞄准试探和物理重追。`min_stop_margin_mm` 保留边缘的有符号浮点残差。未定义口径的零净空字段不能解释为真实间隙。

`clearance --radii radii.json` 接受覆盖所有物理面的假设半径数组，每项不得缩小已有口径。`--tolerances tol.json` 接受逐面非负半宽 `[曲率误差,到下一面间距误差,半径误差]`。球冠域不成立时不报告分离。零间距、薄边、物理光阑合法性和题目最小间隙要求需要分别判断。

`spot` 采用物理光阑面积均匀积分。`16×64` 和 `32×128` 的积分点之外各加 128 或 256 个边缘样本及一条主光线。细网格方位角偏移 0.351 个采样步。任一光线失败或内部残差越限都不对该网格出分。`footprint_witnesses` 可用于 `aim`。未知口径时用采样到的最大光线高度辅助排查，仅给出有限采样范围。广角几何光斑无法换算为比赛 MTF。

对第一、三题可给 `spot` 传入 `--target`，得到固定 G 时 C 的条件上限和固定 C 时 G 的条件上限。自由移动整个传感器的收益只作旁注。`levers` 追加实光线伴随导数，保持当前介质顺序、通光分支和归一化瞳面坐标。改变光阑半径、间距或材料后若发生裁光或接触切换，一阶导数无法覆盖这一事件。

### 广角报告

`contrast` 和 `budget` 接受 W6 的 `dense` 双网格报告。没有文件指纹的旧报告可用于这两种内部分析。`contrast` 的差值为候选减参考。`axis_by_FdC` 是混合两份设计复数后的 Shapley 分摊，`invariant_by_FdC` 只用各自设计内部的相对相位。两套都分摊同一总分差，不能相加。`budget` 的平移上限取 0 至 25 µm，`--side` 可取 16、32、64、128。数值上下界只涉及固定单色像形的平移模型。

`bind` 需要新版 [w6audit.py](../Optiland-WideAngle/w6audit.py) 直接读取镜头生成的 `--dense` 报告，以及新版 [w6clear.py](../Optiland-WideAngle/w6clear.py) 的边缘报告。两者取读取时的处方和目录原始字节做 SHA-256。转换状态、同名异内容文件、重复匹配行和缺指纹的旧文件不能用于严格核对。`levers wide` 同样要求新版磁盘报告。

[H7 证据入口](../H7/evidence.py) 默认按指纹关联新版报告。两边都是旧报告时要求路径唯一匹配。设置 `OPTICS_LAB_ATTRIBUTION=1` 才要求处方和目录逐项严格绑定、边缘见证重追以及广角归因。旧报告不会被事后补签。文件摘要用于识别内容，不能证明来源可信。

### 批次与输出

`manifest.json` 是名称到参数数组的映射。所有相对路径从作业工作目录解析，最多 32 项，不支持嵌套批次、独立输出参数或 shell 命令。批量的 `trace` 和 `aim` 要求 `--summary`。

```json
{
  "original": ["abcd", "wide", "models/w6blank2.optiland.json"],
  "fixed": ["swap2", "wide", "models/w6blank2.optiland.json", "--slots", "4", "5"],
  "matched": ["swap2", "wide", "models/w6blank2.optiland.json", "--slots", "4", "5", "--compensate"]
}
```

批次共享首次读入的文件、解析后的处方、近轴切口和去重后的 GPU 材料表。可恢复的输入错误写入各自记录，批次随后以失败状态退出。设备故障会向上传播。`completed` 只表示该入口结束，光线、几何、双网格和证据是否成立要分别查看相应字段。

CLI 使用同目录临时文件，严格 JSON 编码后以硬链接发布，目标存在即失败。报告记录版本、参数、输入文件与相关源文件的摘要、GPU 分配及数值精度。运行期间若检测到源文件变化则不发布。每次选择新输出名。
