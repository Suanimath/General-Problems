# Windows 交接 · L04 50 mm RESTORE

目标是复现公开示例，建立独立验证流程。只跑 RESTORE，不改进算法，不与 SOTA 竞争。用户因 Mac 发热手动停止，Windows 端先确认环境，等用户明确要求再启动计算。

## 已经保存

- [Mac CPU 脚本与协议](README.md) 使用 Python 3.11、JAX 0.5.3、float64。上游 [固定提交](https://github.com/ArjunTeh/automated_lens_design/tree/16c6dd6c0db7067120a92a368df47be5459c7331) 在运行时单独获取。
- [配置](mac-partial/config.yaml) 仅替换了输出目录。[起点](mac-partial/initial.json) 含原日志的初值及按同一配置重新加载、回缩的面表。[逐步记录](mac-partial/steps.jsonl) 是 70 个完整外步，含物理面表、损失、事件和秒数。未完成 500 轮，没有最终候选池、优化器状态和随机数状态。不能从第 71 轮精确续跑。正式复现须从头启动，另开输出目录。不要把这份记录作为完整 archive.json 输入。
- 四个 NumPy 单元测试通过。Mac 起点 J 为 0.7224633476126415，独立复算约 0.7224633476128126。前 57 轮和起点用原 JAX 目标重算最大绝对差约 1.14e-13。第 12、48、55 轮解析交点与原求交出现差异，附加上游牛顿迭代上限的诊断后差值均小于 1e-7。未完成全程验证。diagnose.py 只诊断，不改变主评分。

## Windows 端下一步

1. 在 Windows 安装当前 NVIDIA 驱动和 [WSL2 Ubuntu](https://learn.microsoft.com/windows/wsl/install)。在 PowerShell 用 `wsl -l -v` 检查版本，在 Ubuntu 用 `nvidia-smi` 查看 RTX 5060 Ti 和实际显存。按照 [OpenAI 文档](https://developers.openai.com/codex/app/windows/) 将桌面端 Agent environment 设为 WSL 并重启，打开 Ubuntu 下的仓库。
2. 这里的 benchmark.sh 使用 Mac 的 /usr/bin/time -l，run.py 与 replay.py 均强制 CPU。不要直接当 GPU 入口运行。保留 Mac 入口，单独准备 Linux 计时及 GPU 环境，优先检查作者 requirements.txt 的 jax[cuda12]==0.5.3。按 [JAX 指南](https://docs.jax.dev/en/latest/installation.html) 检查兼容性，WSL2 GPU 支持为实验性。Mac 的 requirements.lock 不含 CUDA 插件。任何版本变更均另存记录。
3. 检查 JAX 实际设备并在 GPU 上同步完成小型双精度计算，禁止静默回退 CPU。确认后先核对起点、运行少量外步并观察显存和温度。保持双种子 1、每轮 20 步、池容量 5、四场共 5000 条光线。正式预算为 500 轮。不同后端随机轨迹可能分叉。
4. 完整运行后分别用 verify.py、replay.py 和 diagnose.py 复核。解析追迹与原始代码的差异会使验证脚本返回非零，保留报告并检查成因。不得将历史最低分冒充已提交的最终池首。
