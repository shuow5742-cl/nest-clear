# PLC 实时坐标（40911/40913/40915）稳定读取审计报告（T113）

> 长期规定：PLC 发出信号（到位/请求）后，算法读取实时坐标（40911/40913/40915）**必须等读数稳定后再取数**——PLC 实时坐标刚到位时不稳定。适用于所有用于计算、判定、记录的实时坐标读取点（纯界面显示坐标刷新除外）。

## 1. 全代码库实时坐标读取点清单

通过检索 `read_real32_block`、`actual_x`、`actual_xyz`、`operation: "actual"`、`actual_probe`、`40911` 等关键字，梳理出全仓库所有读取 PLC 实时坐标的位置如下：

| # | 流程 / 功能码 | 代码位置 | 读取时机 | 改造前是否等待稳定 | 改造前参数与策略 | 参数是否与 `arrival_settle` 一致 | T113 改造方案 |
|---|---|---|---|---|---|---|---|
| 1 | 生产挑毛拍照位（1 / 20 / 60，coarse & fine） | `src/nest_clear/flow/leaves.py` (`CheckArrival`) ← `src/nest_clear/flow/picking.py` (`work_branch`) | PLC 发 1/20/60 通知相机到位拍照前 | **已有** | `config.arrival_settle`：`interval=0.05s`，`samples=4`，`jitter=0.02mm`，`timeout=1.0s`；滑动窗口；超时记录 `arrival_warning` 并取最后窗口均值继续 | 一致（基准配置） | 改用公共 `PositionSettler`，事件补充 `range_mm`、`max_range_mm`、`sample_count`、`timed_out`、`wait_s` |
| 2 | 80 主相机标定 | `src/nest_clear/flow/camera_calibration.py` (`camera_branch`) | 每次收到 PLC 80（初始与各视角到位） | **无（立即单次读取）** | 无稳定等待（`actual_probe` 仅做拍照前后诊断记录，不参与计算） | 不一致（缺失） | 改为 `SettlePosition`，默认用 `config.arrival_settle`，有目标位时传入 `target` + `position_tolerance_mm`；超时记录 `camcal_arrival` 并取最后窗口均值继续交由 `Prepare` 判定（不改 82/999 语义） |
| 3 | 90 工具偏移标定（40905=1，三角定位首视角原点） | `src/nest_clear/flow/tool_offset.py` (`read_triangulation_origin`) | 首次收到 90 时读取 `first_pose` | **无（立即单次读取）** | 单次 `operation: actual` 直接写入 `first_pose`，再作为首样本拼入后续 `settle()` | 不一致（首读未稳定） | 取消未稳定首读，统一走 `settle_triangulate` 稳定后将稳定均值赋给 `first_pose` |
| 4 | 90 / 100 / 110 工具偏移标定（40905=1） | `src/nest_clear/flow/tool_offset.py` (`settle_triangulate`, `settle_tool`) + `src/nest_clear/flow/sampling.py` (`DeviceSampling.settle`) | 90 各视角到位拍照前；100/110 工具到位拍照前 | **已有** | `config.tool_offset`：`settle_window_s=0.5s`，`settle_samples=6`（间隔 0.1s），`jitter_tol_mm=0.02mm`，最多 3 轮（约 1.5s，每轮清空而非滑动窗口）；不稳报 `TOOLOFFSET-SETTLE`（回 99） | 不一致（非滑动窗口、无 target 判定、未记录诊断） | 统一走公共 `PositionSettler` 滑动窗口（保留 `tool_offset` 参数覆盖，超时 3 轮时长，有目标时带 `target`+`tol`），超时仍报 `TOOLOFFSET-SETTLE`（回 99），记录 `tooloffset_arrival` 与会话 `arrivals` |
| 5 | 100 / 110 换针对刀（40905=2） | `src/nest_clear/flow/calibration.py` (`calibration_branch`) | 每次收到 100/110 到位后、位置检查与采图前 | **无（立即单次读取）** | 无稳定等待 | 不一致（缺失） | 改为 `SettlePosition`（默认 `arrival_settle`，带 `expected=session['last_position']` + `position_tolerance_mm`）；超时记录 `tooltip_arrival` 与 `session['arrivals']` 并取最后窗口均值继续交由 `CheckPosition` 判定（不改 131 语义） |
| 6 | 130 换针对刀完成核对（40905=2） | `src/nest_clear/flow/calibration.py` (`finish_branch`) | 收到 130 后核对 `calibration_final` 与实时坐标一致性 | **无（立即单次读取）** | 无稳定等待 | 不一致（缺失） | 改为 `SettlePosition`（默认 `arrival_settle`，未偏移时带 `baseline.p0` + `position_tolerance_mm`）；超时记录 `tooltip_arrival` 并取均值继续交由 `SaveCompensation` 核对（不改 131 语义） |
| 7 | 150 / 155 / 156 挑取精度标定 | `src/nest_clear/flow/pick_accuracy.py` (`settle_arrival`, `settle_tool`, `settle_z`) | 155 相机到位；156 点击【计算补偿】；156 点击【记录下针 Z】 | **已有** | 155 & 156 XY 复用 `DeviceSampling.settle`（`0.5s/6次/0.02mm`，3 轮）；156 Z 用 `settle_z`（`0.5s/6次/0.02mm`，仅 Z 轴，1 轮） | 不一致（非滑动窗口，未统一记录诊断） | 统一走公共 `PositionSettler`（155 带 `target`+`position_tolerance_mm`；156 XY/Z 按原配置与原提示/失败策略），记录 `pickacc_arrival` 与 `session['arrivals']` |
| 8 | 160 下针深度标定（T90） | `src/nest_clear/flow/depth_calibration.py` (`DepthCalibration.settle`) | 每次 160 相机到位后 | **已有** | `config.depth_calibration`：`settle_samples=6`，`settle_window_s=0.5s`（间隔 0.1s），`jitter_tol_mm=0.02mm`，`position_tolerance_mm=0.01mm`，`arrival_timeout_s=2.0s`；滑动窗口 + 到位公差；超时取均值继续并写 `arrivals.csv` | 参数按流程定制，算法与公共函数一致 | 改用公共 `PositionSettler`，保持 `depth_calibration` 参数与 `arrivals.csv`/事件格式完全兼容 |
| 9 | 100 / 110 / 130 自动对刀基准建立（40905=3，T97） | `src/nest_clear/flow/auto_baseline.py` (`AutoBaseline.wait_for_position`) | 每步 100/110 到位及 130 原地复测 | **已有** | `auto_baseline` 配置：`arrival_window_s=0.10s`，`arrival_samples=3`（间隔 0.05s），`arrival_jitter_mm=0.01mm`，`arrival_tol_mm=0.01mm`，`arrival_timeout_s=2.0s`；滑动窗口 + 到位公差；超时取均值继续并记录 | 参数按流程定制，算法与公共函数一致 | 改用公共 `PositionSettler`，`auto_baseline_arrival` 补充 `range_mm`、`max_range_mm`、`sample_count`、`timed_out`，且首步 `set_initial` 使用稳定均值 |
| 10 | 手动对刀基准建立（界面后台会话） | `src/nest_clear/baseline/session.py` (`BaselineSession._stable_position`) | 用户点击【对刀基准】采集 P0 | **已有** | 同步循环复用 `tool_offset` 参数（`6次/0.5s/0.02mm`，3 轮）；不稳抛 `ValueError` | 不一致（非滑动窗口，未记录事件） | 改为调用公共 `read_stable_position(...)`，并发出 `baseline_arrival` 事件记录等待时长/样本数/极差/是否超时 |
| 11 | 离线对刀基准命令行工具 | `src/nest_clear/tools/tooltip_baseline.py` (`_capture`) | CLI 采集基准帧时读取实时坐标 | **无（立即单次读取）** | 直接 `client.read_real32_block(address, 3)` | 不一致（缺失） | 改为调用公共 `read_stable_position(client, contract, config=app)` 并将诊断写入帧记录与事件 |
| 12 | 130 最终标定反馈寄存器（40917–40927） | `src/nest_clear/workers/plc.py` (`calibration_final`) ← `tool_offset.py:366`, `calibration.py:155` | 130 核对 PLC 锁存最终坐标 | 不适用 | 读取的是 PLC 锁存寄存器 40917–40921 / 40923–40927，非 40911 实时坐标 | — | 保持不变 |
| 13 | 界面实时坐标预览刷新（排除项） | `src/nest_clear/supervisor/runner.py:558` (`preview_xyz`) | 界面预览每 0.5s 刷新显示 | 无（纯显示） | 直接读取用于 UI 展示 | — | 依规定“纯界面显示用的坐标刷新可不等”，保持不变 |

## 2. 统一方案设计

### 2.1 公共模块 `src/nest_clear/comm/position.py`

提供两个核心原语（纯标准库实现，不依赖 `cv2`/`numpy`/`yaml`）：

1. **`PositionSettleResult`**（不可变诊断对象）：
   - `xyz: tuple[float, float, float]`（最后窗口均值）
   - `wait_s: float`（等待时长，秒）
   - `sample_count: int`（总采样次数）
   - `range_mm: tuple[float, float, float]`（最后窗口 X/Y/Z 极差，mm）
   - `max_range_mm: float`（三轴最大极差，mm）
   - `timed_out: bool`（是否超时）
   - `stable: bool`（窗口极差是否满足 `jitter_mm`）
   - `in_tolerance: bool`（提供 `target` 与 `tol_mm` 时，均值偏差是否满足 `≤ tol_mm`）
   - `samples: tuple[tuple[float, tuple[float, float, float]], ...]`（原始采样轨迹）
   - `to_record() -> dict`：输出标准诊断字段（`wait_s`, `sample_count`, `range_mm`, `max_range_mm`, `timed_out`, `stable`, `in_tolerance`）。

2. **`PositionSettler`**（非阻塞滑动窗口状态机）：
   - 供异步行为树节点（`CheckArrival`、`SettlePosition`、`DeviceSampling`、`DepthCalibration`、`AutoBaseline`）复用，保证所有异步流程与同步函数使用完全一致的滑动窗口稳定判据。

3. **`read_stable_position(io, contract=None, *, interval_s=None, samples=None, jitter_mm=None, timeout_s=None, target=None, tol_mm=None, ...)`**：
   - 基于 `PositionSettler` 的同步公共入口，返回 `(xyz_mean, PositionSettleResult)`。
   - 默认参数取 `config.arrival_settle`（`sample_interval_s=0.05`、`settle_samples=4`、`jitter_tol_mm=0.02`、`settle_timeout_s=1.0`），支持按流程覆盖。
   - 兼容 `PLCClient`/`ModbusIO`（`read_real32_block`）、`PlcWorker`（`execute({"operation": "actual"})`）以及可调用读取函数。
   - 提供 `target` 和 `tol_mm` 时，同时要求窗口均值与目标偏差 `≤ tol_mm`。

### 2.2 超时策略与兼容性

- 不改动任何 `config/` 下文件，不改动协议、功能码与错误码含义。
- 各流程保持原有超时策略：
  - **记录并取最后窗口均值继续**：生产挑毛（1/20/60）、80 相机标定、40905=2 换针对刀（100/110/130）、160 下针深度标定、40905=3 自动对刀基准、CLI 基准采集。
  - **报错 / 提示重试**：90/100/110 工具偏移标定（`TOOLOFFSET-SETTLE` → 99）、155 挑取精度相机到位（999）、156 挑取精度工具 XY/Z（界面提示重新点击）、手动对刀基准（抛 `ValueError` 提示等待稳定后再按）。
- 所有稳定读取均在对应流程事件/记录中写入：`wait_s`、`sample_count`、`range_mm`（极差）、`timed_out`。
