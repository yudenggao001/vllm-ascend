# infer_turbo 团队开发与安装指南

`infer_turbo` 是面向 `vllm==0.30.0` 和 `vllm-ascend==0.30.0` 的增量插件。团队成员向 `yudenggao001/vllm-ascend` 的 `infer_turbo` 分支提交优化。CI 将已合入的优化一起打成一个 wheel，用户可以直接安装目标版本，无需逐个安装历史补丁。

本指南的验收范围是 wheel 的构建、安装、插件入口发现和双进程 CPU 数值测试。首次验证已在 Windows 和 Ubuntu 上通过；NPU 推理精度和加速效果需单独测量。[首次通过的 CI 记录](https://github.com/yudenggao001/vllm-ascend/actions/runs/47738360101)

## 1. 从团队分支拉个人特性分支

首次参与时，在 GitHub 上将团队仓库 fork 到个人账号。如果 GitHub 提示已有同网络的 fork，可以复用个人仓库。以下命令使用 Bash，示例特性分支名为 `feat/quant-allreduce`。将 `YOUR_GITHUB_LOGIN` 换成自己的账号。[团队分支](https://github.com/yudenggao001/vllm-ascend/tree/infer_turbo)

```bash
# 首次配置：origin 指向个人仓库，team 指向团队仓库
git clone https://github.com/YOUR_GITHUB_LOGIN/vllm-ascend.git
cd vllm-ascend
git remote add team https://github.com/yudenggao001/vllm-ascend.git

# 每个新特性都从团队最新提交开始
git fetch team
git switch --no-track -c feat/quant-allreduce team/infer_turbo
```

个人 fork 只需创建一次。开发下一项优化时，重复最后两条命令，并换一个能描述该特性的分支名。

## 2. 以 AllReduce 量化为例新增优化

这项示例已经合入。开发新优化时，可沿着下面的调用路径找对应的修改位置。

| 文件 | AllReduce 示例怎么做 |
| --- | --- |
| [pyproject.toml](pyproject.toml) | 声明包名、版本和基础依赖，并通过 `vllm.general_plugins` 注册 `infer_turbo.plugin:register`。同一 wheel 的后续特性共用此入口。 |
| [plugin.py](src/infer_turbo/plugin.py) | vLLM 启动时调用 `register()`，在当前进程中将 Ascend 平台的通信器切换到 `TurboNPUCommunicator`。 |
| [communicator.py](src/infer_turbo/communicator.py) | 在真实的 `all_reduce()` 调用处判断是否适用。满足条件就调用量化实现，其余情况委托给原通信器。 |
| [quant_allreduce.py](src/infer_turbo/quant_allreduce.py) | 两个 rank 先用 FP32 MAX 得到各通道共用的量化尺度，再对 INT8 编码执行 SUM。每个 rank 的编码限制在 ±63 以内，归约后反量化并写回输入。遇到非有限值时，两端一起回退到 BF16 SUM。 |
| [CPU 测试](../../tests/ut/infer_turbo/test_quant_allreduce.py) | 从已安装的 wheel 读取插件入口，用两个 Gloo 进程检查数值误差、原地更新和非有限值回退。 |

新增优化时，把算法模块放在 `plugins/infer_turbo/src/infer_turbo/`，再从实际执行路径调用它，并在 `tests/ut/infer_turbo/` 增加覆盖该路径的测试。**只改仓库根目录的 `vllm_ascend/` 会漏交付**：Turbo 的打包配置只收集子项目 `src/` 下的 `infer_turbo*` Python 包。如果两项优化共用同一个通信器入口，在已有通信器中明确两者的选择顺序。

当前示例面向 Atlas A2 的普通 TP 通信器，需要 TP=2、`--enforce-eager`，且输入为至少二维、元素数 ≥ 8,388,608 的 NPU BF16 张量（16 MiB 起）。阈值是示例参数。融合 MatMul/AllReduce 或直接调用 HCCL 的路径会绕过该通信器。量化有数值误差，额外的 MAX、转换和同步都会影响性能。

### 提交前在本地复现 wheel 验证

从仓库根目录开始，使用独立的 Python 3.12 环境执行以下命令。临时目录可避免测试意外导入工作区代码。CI 也使用 PyTorch 2.10.0 CPU 和 Gloo，此步骤无需 NPU。

```bash
REPO=$(pwd)
TEST_DIR=$(mktemp -d)
python -m pip install build
python -m build --wheel --outdir "$TEST_DIR/dist" plugins/infer_turbo
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps --force-reinstall "$TEST_DIR"/dist/*.whl
(cd "$TEST_DIR" && python "$REPO/tests/ut/infer_turbo/test_quant_allreduce.py")
```

当前两个测试通过时输出 `Ran 2 tests` 和 `OK`。`--no-deps` 用于这次 CPU 打包测试，跳过 vLLM、Ascend 运行时依赖。覆盖范围包括插件入口函数的发现和导入；真实引擎启动、HCCL 通信和模型性能属于另一项验证。仓库另附[可选的双卡基准脚本](../../tests/e2e/infer_turbo/bench_tp2.py)。

## 3. 将特性 PR 合回团队分支

在仓库根目录提交实际改动。示例将插件源码和单元测试一并提交；若改了基准脚本或工作流，也将对应文件加入提交。

```bash
git add plugins/infer_turbo tests/ut/infer_turbo
git diff --cached --stat
git commit -s -m "feat(infer_turbo): add quantized TP2 AllReduce"
git push -u origin feat/quant-allreduce
```

1. 在 GitHub 创建 PR，选择 **base repository** 为 `yudenggao001/vllm-ascend`，**base** 为 `infer_turbo`，**head repository** 为个人 fork，**compare** 为 `feat/quant-allreduce`。提交前确认页面上的变更文件只有本次特性涉及的内容。
2. 在 PR 中写明调用入口、生效条件、回退行为和测试结果。若同一入口已有其他优化先合入，将最新的 `team/infer_turbo` 合并到个人特性分支，解决冲突后重新测试并推送。
3. 查看 PR 的 **Checks → infer_turbo wheel → build-and-test**。该任务构建 wheel、安装 wheel、在源码目录外运行 CPU 测试并上传产物。评审通过后，将 PR 合入团队的 `infer_turbo` 分支。[工作流配置](../../.github/workflows/infer_turbo_wheel.yml)

## 4. 下载合入后 CI 构建的 wheel

改动涉及插件、对应测试或该工作流时，合入后的 `push` 会触发团队分支重新构建。**认准分支和提交 SHA**：即使两个提交的包版本都叫 `0.1.0`，从不同运行下载的同名 wheel 也可能包含不同代码。正式分发新版本时，在 `pyproject.toml` 中更新 `version`。

1. 登录 GitHub，打开团队仓库的 [infer_turbo wheel 工作流](https://github.com/yudenggao001/vllm-ascend/actions/workflows/infer_turbo_wheel.yml)。
2. 选择分支为 `infer_turbo`、事件为 `push`、提交 SHA 与目标合入记录一致的成功运行。
3. 在运行摘要的 **Artifacts** 区域下载 **infer_turbo-wheel**，解压 ZIP。当前 0.1.0 示例文件为 `infer_turbo-0.1.0-py3-none-any.whl`。

已登录 GitHub CLI 的成员也可以运行下面的命令。将 `RUN_ID` 换成所选运行页面地址中 `/actions/runs/` 后面的数字。CLI 会直接解压到指定目录。[GitHub 产物下载说明](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts)

```bash
gh run download RUN_ID --repo yudenggao001/vllm-ascend \
  --name infer_turbo-wheel --dir ./wheel-download
```

## 5. 在已有 vLLM Ascend 0.30.0 的环境中安装

将解压后的 wheel 复制到每个 worker 的 Python 环境。在 wheel 所在目录，用启动 vLLM 的同一个解释器安装。以下命令以 0.1.0 为例，其他版本请替换文件名。

```bash
python -m pip show vllm vllm-ascend
# 确认两者均为 0.30.0 后安装本地 wheel
python -m pip install --no-index ./infer_turbo-0.1.0-py3-none-any.whl
python -m pip check
python -m pip show infer_turbo
```

若验证环境已有相同版本号、此次下载的是另一个提交的 wheel，可先执行 `python -m pip uninstall -y infer_turbo`，再执行上述安装命令，确保当前安装对应所选 CI 运行。

安装完成后重启引擎和所有 worker。vLLM 默认发现插件；如果部署显式设置了 `VLLM_PLUGINS`，将 `infer_turbo` 追加到已有名单，并让所有 worker 使用相同配置。可用下面的命令检查包名、版本和注册入口：

```bash
python -c "from importlib.metadata import distribution; d = distribution('infer_turbo'); print(d.version, [(e.name, e.value) for e in d.entry_points if e.group == 'vllm.general_plugins'])"
```

0.1.0 应显示 `infer_turbo.plugin:register`。需要关闭单项优化时，在已有 `--additional-config` 中合入 `{"infer_turbo_quant_allreduce": false}` 并重启。需要回滚整个插件时，在每个 worker 执行 `python -m pip uninstall -y infer_turbo` 并重启。
