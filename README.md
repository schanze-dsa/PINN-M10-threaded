# M10 三维螺纹接触 PINN

主入口是 [m10.py](m10.py)。本仓库保留 UPDATE66 的多尺度界面力 PINN 训练、接触修正、四体 Newton 续算和全节点独立复算。内部数值实现集中在 `solver/`。

## 当前实测结果

| 工况和候选 | 独立复算的最大逐体平衡残差 | 加载步验收 |
|---|---:|---|
| 0.03° 的 PAIR7_EVENT_REPAIR 候选 | 0.82464% | 原生接触与历史等价性待通过 |
| 从 0° 父状态独立求解 0.003°，第27轮 | 6.80038%（体2） | 逐体门槛为1%，正式接受0步 |

这两行属于不同的加载路径。0.003° 分支复用冻结的5401个网络参数，通过当前接触本构计算力，更新位移并复算四体平衡。上述结果截至2026年12月1日第27轮独立报告；15° 的 PINN 加载结果待完成。

## 运行已验证分支

使用 Windows 64 位、Python 3.8、原求解环境的 MKL PARDISO 和依赖。若 MKL 未在搜索路径中，设置 `PYPARDISO_MKL_RT`。训练仅使用物理输入及残差。

```powershell
python -m pip install -r requirements.txt
$env:M10_DATA_ROOT = 'D:/path/to/interface_operator_20261029'
python m10.py --help
python m10.py train --prepare-only
```

| 命令 | 用途与所需输入 |
|---|---|
| `python m10.py train` | 从训练器指定的多尺度检查点续训。UPDATE66 是这一训练分支保存的第66次更新。|
| `python m10.py repair SOURCE AUDIT NEW_OUTPUT` | 用对应的同角度来源目录和审计目录执行0.03°第7对粘滑事件修正。|
| `python m10.py solve CHECKPOINT NEW_OUTPUT` | 从一个经过独立全节点复算的0.003°续算目录继续，保留一次常规 Newton 更新的预算，并输出独立复算报告。|

这三个命令分别接管各自的本地物理工件。运行需要原模型网格、边界、接触采样、0°父状态、矩阵及对应阶段的检查点。公共仓库提供源码。这些大型输入另行保管。将代码按项目相对路径读取的输入放在 `solver/` 下，例如 `solver/model_inputs/`；将算子和作业工件放在 `M10_DATA_ROOT` 下。原始快照中的文件哈希和绝对路径须与运行环境匹配。每次续算使用新的输出目录。
