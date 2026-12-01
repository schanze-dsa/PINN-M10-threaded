# M10 带螺纹接触 PINN

四体 M10 螺栓拧紧算例，包含螺纹接触对 11。当前方法以网络预测界面法向和切向牵引，通过当前构形的体响应算子恢复位移，按原始接触律、平衡及历史状态做验收。仓库同时保留可独立启动的首步 PINN 基线，用于从模型几何和边界输入复现实验起点。

## 环境

在 Windows 64 位、Python 3.8.20 下验证。安装 Python 依赖后，可运行以下单测。当前构形算子另外需要 Intel MKL PARDISO 运行库。若 MKL 未在环境路径中，设置 `PYPARDISO_MKL_RT` 指向本机的 MKL 运行库。仓库包含 PyPardiso 0.4.6 的 Python 封装及其许可证。

```powershell
python -m pip install -r requirements.txt
$env:CUDA_VISIBLE_DEVICES = '-1'
python -m unittest discover -p 'test_*.py'
```

## 从原始输入启动首步基线

准备同一 M10 算例的 `ds.dat`、初始化控制日志 `solve.out` 和弱弹簧导出表 `boundary_verification/weak_springs.csv`。弹簧表可用 `prepare_boundary_export.py` 生成的 MAPDL 命令从原始输入数据库导出。下面的训练只使用网格、载荷、约束、材料及接触设置。

```powershell
$env:M10_ANSYS_MECH_DIR = 'D:/path/to/ANSYS/MECH'
python extract_reference.py
python extract_boundary_inputs.py
python prepare_training.py
python train_first_increment.py --angle-deg 0.03 --output artifacts/baseline_003
```

已有 `model_inputs/` 与 `training_inputs/` 时，可直接运行最后一条命令。首步基线采用初始接触配对，适合验证输入和 PINN 残差流程。

## 当前构形算子与完整加载入口

### UPDATE66 三维螺栓首增量续算

`retry_update66_spin_path_20261117.py` 从同一加载角的已复算候选恢复，冻结 5401 个 PINN 参数，在四体 Newton 迭代中更新接触几何、法向压力和摩擦返回映射。支撑增减事件会触发历史核验和重新线性化。`continue_spin_cached.py` 在相同构形的线搜索中复用接触几何积分。两者都依赖原模型输入、0° 父状态和已有本地检查点。0.003° 候选需要逐体平衡及原生接触和历史验收才能提交。

```powershell
python continue_spin_cached.py --help
python -m unittest test_spin_geometry_cache test_update66_spin_batch_events test_update66_spin_event_progress test_update66_spin_support_event
```

- `train_joint_current_increment_20261102.py` 和 `solve_current_m10_increment.py` 实现当前构形下的界面训练。
- `build_increment_operator.py` 构建当前构形算子，`increment_physical_replay.py` 独立复算候选场。
- `run_same_load_outer_20261110.py` 续算现有 0.03° 首步。它依赖原模型输入、已复算的种子、已有算子和续训记录。
- `run_m10_full_experiment.py` 接管已完成且有独立复算的首步作业。每个加载步通过验收后才会推进，终点为 15°。

将已有数值工件放在本地，通过 `M10_DATA_ROOT` 指定原算子数据目录。算例输入和证据文件按源码中的相对目录放在仓库旁的对应位置。续训会核对检查点、状态、原始输入和源码快照，归档中的绝对路径需要能在运行机器上访问。可先用 `--help` 检查入口参数。

```powershell
$env:M10_DATA_ROOT = 'D:/path/to/interface_operator_20261029'
python run_m10_full_experiment.py --help
```

当前首步仍在求解，15° 完整实验待通过接触力、耗散和跨步历史等独立验收。网格和 FEM 输出、权重、检查点、矩阵缓存与日志均由本地输入和作业目录管理。`SOURCE_MANIFEST.json` 记录原始源码与发行副本的哈希。
