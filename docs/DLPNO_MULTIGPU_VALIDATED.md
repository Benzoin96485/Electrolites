# DLPNO 解析梯度：使用、多卡配置与验证

更新于 2026-12-15。本版本包含闭壳层 RHF 的局域 MP2、CCSD、半正则 T0
和迭代 T1 解析梯度，以及共享能量/梯度前向与多卡源项计算。
104 原子体系已完成单卡/四卡完整梯度比较；120 原子三维水团簇已完成
完整解析梯度和两个分量、两个步长的独立有限差分。

理论见 [解析导数](DLPNO_ANALYTIC_GRADIENT.md) 和
[局域伴随方程](DLPNO_LOCAL_ADJOINT.md)；接口细节见
[共享前向](DLPNO_SHARED_FORWARD.md)。早期失败、容量筛选和候选实验保留于
[历史记录](DLPNO_MULTIGPU_HISTORY.md)，不代表当前验证状态。

## 使用

需要 NumPy、SciPy、PySCF；GPU 路径还需要与 CUDA 匹配的 CuPy 和 GPU4PySCF。
先在小体系上核对环境和精度。闭壳层参考态、Boys 轨道和相关振幅都应严格收敛。
梯度单位为 Eh/bohr，力为梯度的负值。

CPU 最小示例：

```python
from pyscf import gto, scf
from electrolites.dlpno.local import LocalDLPNO

mol = gto.M(atom='O 0 0 0; H 0 .76 .59; H .07 -.75 .57',
            basis='6-31g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
assert mf.converged
local = LocalDLPNO(mf, pno='normal', triples='t1',
                  lmo_cut=1e-6, pao_cut=1e-6,
                  E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10,
                  MAXITER=150, T_CUT_ITER=0.)
gradient = local.nuc_grad_method()
energy, de = gradient.energy_and_gradient()
```

从仓库根目录运行 GPU 示例（结果写到仓库外）：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python benchmarks/dlpno_shared_gradient.py --profile 4 --output /tmp/dlpno-water.json
```

[示例程序](../benchmarks/dlpno_shared_gradient.py) 默认是非对称 H2O/6-31G，
也接受 `--xyz molecule.xyz --basis def2-svp`。它重新求解 DF-RHF 和 Boys，
输出能量、所有梯度分量和计时，没有加载历史相关振幅。
`--profile 1` 使用单卡配置。可见 GPU 由分配环境设置；四卡时主进程需要同时
看到四张卡，以执行 T1 分片算子及设备间访问。

配置文件是 [dlpno_multigpu_profiles.json](../benchmarks/dlpno_multigpu_profiles.json)：

- `profiles["1"]`：小体系验证过的单卡配置。
- `profiles["4"]`：120 原子验证使用的四卡配置，关闭额外图缓存。
- `measured_profiles`：104 原子单卡/四卡、120 原子四卡的实际数值配置。

这些是 A100-80GB 的显式配置，不会根据机器内存自动调整。容量上限、分组大小和
缓存预算需要按设备检查。104 原子单卡测量还在 T1 伴随阶段释放了源项池的空闲
保留块；该实验调度动作未变成通用默认行为，不能仅加载配置就承诺相同容量。
环境变量必须早于导入 GPU/梯度模块设置。示例使用 `__main__` 入口，避免派生
工作进程重复执行计算，并让参考态 GPU 库只初始化一张卡。

共享接口要求新建的局域驱动：不要先调用 `local.kernel()`。需要保留传统独立
能量比较时，仍可用 `local.kernel(); local.nuc_grad_method(...).kernel()`。
共享接口的 `independent_energy_check=False` 是明确的诊断，不能把同一张图的
能量重复读取当作独立验证。

## 多卡计算如何划分

相关图由主进程组织。PNO/TNO 子空间、局域积分与源项按区域交给常驻 GPU
工作进程；按局域工作量分配任务，受每个进程的私有内存预算约束。
共享主机输入、延迟读取、受限缓存和检查点反向重放减少重复传输和存储。
大三元组可回退到精确无填充公式。迭代 T1 算子跨设备分片，主卡协调 Krylov
求解；MP2/CCSD 伴随和全局 Boys/CPHF 响应仍有主卡工作，因此四卡不等于四倍。
`DLPNO_NGPU=1` 约束独立能量路径，不会关闭由 `DLPNO_RESIDENT_REGION_DEVICES`
和 `DLPNO_TRIPLES_RESIDENT_DEVICES` 指定的梯度并行。

最新集成还包含设备索引复用、源项导数缓冲、选择性图缓存、轻量工作进程导入、
T1 图捕获容量准入与精确回退、作用域内垃圾回收控制，以及受检查的 PNO 振幅
初值变换。这些都不放宽物理截断或求解器收敛阈值。共享前向省去整次独立相关
能计算；局域检查点重放仍可能重复构建中间量。

## 实测结果和边界

以下为 NormalPNO DLPNO-CCSD(T1)、冻结芯、def2-SVP、FP64；GPU 均为
A100-SXM4-80GB。完整梯度计时从已准备好的 SCF/Boys 参考态开始，包括新建
局域设置、相关图、伴随求解、积分及轨道导数收缩和清理，不包括此前参考态准备。

| 体系 | 规模 | 完整梯度时间 | 独立检查 |
|---|---|---|---|
| C34H70 | 104 原子，826 AO，103 个相关占据轨道 | 单卡 5612.96 s；四卡 3050.47 s | 全部 312 分量的单/四卡最大差 1.42e-9 Eh/bohr；保存的两个分量、两个步长 FD 最大误差 3.02e-8 |
| 三维 (H2O)40 | 120 原子，960 AO，160 个相关占据轨道 | 四卡 2831.96 s（47.2 min） | 全部 360 分量已算出；独立 FD 抽查两个分量、两个步长，最大误差 1.09e-7 Eh/bohr |

104 原子实用配置加速为 **1.840 倍**；含进程启动则为 1.832 倍。单卡额外图
缓存关闭并计入空闲池释放，两者来自不同节点、同型号 GPU、各一次测量。因此
这是可运行配置的时间比较，不是严格固定配置的硬件强标度曲线。120 原子尚无
匹配的单卡完整梯度，不能用两个不同分子的时间推出并行加速。

120 原子完整梯度的主机峰值为 **327.06 GiB**，四张卡采样峰值分别为
61.41 / 24.68 / 16.22 / 15.34 GiB。主机内存是当前扩容约束；256 GiB 主机
不足以复现这一完整梯度。144 原子候选仅准备了几何，没有提交，尚无最大原子数
或四卡容量上限的结论。水团簇是合成紧凑非周期三维构型，未做几何优化。

## 闭壳层局域反传优化

本轮在已有的批量 MP2、TNO 基底缓存和多卡源项计算上做了两处改动。
代码版本为 `ebbddae`，对照版本为 `c57521a`。
[测量记录](../benchmarks/data/dlpno_coarse_projections_20261215.json)
包含每次计时和完整水分子梯度。上文两个大体系的数据来自此前版本。

- **MP2 投影导数**与开壳层复用[同一套公式](DLPNO_OPEN_GRADIENT.md#projection-derivatives)。
  求重叠、振幅和权重的全部导数时，矩阵乘法从 8 次减到 5 次。
  只求振幅转置时仍为 2 次。作业 63286350 在 A100 40 GB 上对 5 组
  FP64 矩阵进行交替计时，每组取 7 轮、每轮 80 次调用的中位数。
  投影反传内核加速 1.356–1.382 倍。
- **T0 预筛选**保留每个三元组的独立能量依赖，只有被筛掉的项进入筛选修正。
  多卡工作进程仅在该批全部能量权重严格为零时跳过反传。混合批次仍完整计算。
  可重复求导时保留未用的检查点，最后一次反传释放对应的缓存。
  `DLPNO_SPLIT_T0_SCREEN=0` 可恢复预筛选能量向量的原有连接方式。
  工作进程对全零权重的判断独立生效。

RHF/6-31G 水分子使用 `tests/test_dlpno_gradient.py` 的几何及
`STRESS`、`TIGHT` 设置，另设 `T_CUT_TRIPLES_WEAK=2e-5` 使部分修正非零。
16 个初筛三元组中有 8 个被筛掉，修正为 −6.28032e−5 Eh。
逐项检查点重算次数从 16 减至 8。CPU 和 GPU 三元组路径分别切换新旧依赖，
各自所得的 9 个梯度分量均一致。独立位移 ±1e−4 bohr 后，强对、保留三元组
及最终 PNO/TNO 维数均未改变。第一个氢的 z 分量与中心差分相差
2.63e−10 Eh/bohr 以内。

作业 63287163 在同一节点用两张 GPU 分配 PNO 和三元组源项，开启批量 MP2、
共享检查点和显存中的导数缓存。每批最多 2 个三元组，8 批中跳过了 3 批。
每个版本在单独进程中预热一次，再取 3 次中位数。两版均从已收敛的能量计算
开始。相对普通 CPU 检查点梯度的最大偏差小于 2e−15 Eh/bohr。

| 计时范围 | 原版（秒） | 新版（秒） | 加速比 |
|---|---:|---:|---:|
| T0 预筛选反传 | 0.2256 | 0.1393 | 1.619× |
| 振幅伴随阶段 | 2.1371 | 2.0851 | 1.025× |
| 完整梯度 | 3.2416 | 3.1998 | 1.013× |

这个小体系的完整梯度收益很小，未据此追加大体系任务。以下命令可分别检查
分量差分和双卡批次复用。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q tests/test_dlpno_coarse_projections.py
python -m pytest -q tests/test_dlpno_screened_batches_gpu.py
```

## 120 原子有限差分

共完成 1 个中心点和 8 个独立位移能量；每个位移重新优化 SCF、Boys、PNO/TNO
及相关振幅。物理阈值一致，所有检查的离散选择及按物理身份匹配的三元组记录
稳定。分量采用从零开始的原子编号：

| 分量 | h = 1e-4 bohr 的绝对误差 | h = 5e-5 bohr 的绝对误差 |
|---|---:|---:|
| 原子 0（中心 O），z | 1.08875e-7 | 3.61153e-8 |
| 原子 113（表面 H），y | 5.40065e-8 | 9.03863e-8 |

单位均为 Eh/bohr，验收阈值 1e-6。中心独立总能量与解析路径相差 1.18e-11 Eh。
这是抽样分量验证，加上完整解析梯度的内部残差和平移/转动检查；**没有对全部
360 分量做有限差分**。

差分中的 HF 能量由 [dlpno_reference_energy.py](../benchmarks/dlpno_reference_energy.py)
的 `legacy-gpu` 路径在每个已收敛密度上独立重算，使用相同 `def2-svp-jkfit`
辅助基，不改变密度或模型，也不是拟合解析梯度。最大能量修正仅 6.20e-10 Eh，
但会被小位移放大；直接使用原始 GPU SCF 能量时最大差分误差为 **7.44e-6**，
未通过 1e-6 阈值。上表使用独立 HF 重算能量；两种原始结果均保留。

解析相关求解采用 `E_CONVERGENCE=1e-11`、`R_CONVERGENCE=1e-10`、
`MAXITER=150`、`T_CUT_ITER=0`、`LOCAL_CONVERGENCE=1e-12`；差分仅将能量/
残差收敛收紧到 1e-12/1e-11，最大迭代数增至 200。`lmo_cut=pao_cut=1e-6`。
解析的 MP2/CCSD/T1 伴随残差分别约 2.63e-12 / 3.74e-11 / 2.89e-12；
T1 原始方程残差约 3.66e-9，不能称所有原始残差均小于 1e-10。

8 个位移单点平均耗时 3243.20 s。完整一档步长中央差分需要 `6N=720` 个
能量，若四张卡各算一个独立位移并保持此吞吐，估计约 **162.2 小时**；相对
47.2 分钟解析梯度约 **206 倍**。这只是外推，未运行 720 点，也不包含排队、
参考态准备及不同内存配置的影响；两个步长的全梯度差分还需翻倍。

## 适用范围

- 梯度支持闭壳层 RHF。开壳层单点能支持不代表开壳层梯度已实现。
- 当前只支持非相对论全电子、实轨道和 Boys 局域化；ECP、X2C、溶剂和周期响应未实现。
- 梯度是固定离散选择分支上的连续导数。有限差分跨越域、秩、配对或筛选边界时，必须检查分支；不能冻结轨道/子空间来掩盖问题。
- 局域相关及 RI 导数的 O(N) 结论以局域空间和邻居数有界为条件；精确远对修正、Boys、CPHF 与全局变换分别计量。本次不声称整体梯度已实测线性标度。
- 默认开关与这里显式选用的性能配置不同；新分子、基组、硬件仍需小体系检查。

## 验证、源码与复现记录

本次与 main 合并后的检查通过 95 项 CPU 测试、171 项 GPU 测试及功能注册检查。
初次 CPU 筛选误包含四项需要 CUDA 库的测试，已全部在分配的 GPU 上重跑通过。
新示例的 H2O/6-31G 四卡共享前向，与独立 CPU DF-RHF 加普通 DLPNO(T1)
能量/梯度路径比较：能量差 1.39e-12 Eh，全部 9 分量最大差 7.73e-12 Eh/bohr。
两次小体系检查分配均正常结束。合并时未重新运行 104/120 原子任务。

CPU 检查包括独立能量/梯度、T1 核位移、子空间响应、初值变换和响应重启：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q \
  tests/test_dlpno_shared_forward.py tests/test_dlpno_amplitude_initial.py \
  tests/test_dlpno_local_integrals.py tests/test_dlpno_response_checkpoint.py
```

GPU 回归见 `tests/test_dlpno_*gpu.py`；多设备测试需要实际分配至少两张 GPU。
不要在没有 GPU 的登录节点把这些测试的跳过或初始化失败计为通过。

[机器可读结果和源码清单](../benchmarks/data/dlpno_gradient_validation_20261205.json)
保存数值、验证范围、原始能量差分误差和文件摘要。被验证的历史科学源码清单共
271 项，SHA-256 为
`b590d23636a13ec8867a1cdb62d643c83390d6045cc8e735453622b47a53b9ea`。
本次集成的 90 个 DLPNO 源文件与该快照逐字节匹配；合并同时保留 main 后续的
SCF、响应等更新，因此不能把整个合并树称为历史 271 文件快照。

原始日志、轨道、位移能量及资源账目保留在实验归档，未提交到 Git。归档根目录
`/pscratch/sd/w/weiliang/dlpno-gpu-gradient-20261018/` 下的主要入口：

- `main-shared-forward-20261124/full104-single/comparison-review.json`：单/四卡比较。
- `main-3d-capacity-20261130/water40-full-gradient/gradient.json`：完整 120 原子梯度。
- `main-3d-capacity-20261130/water40-independent-fd-long-20261202/completion-review.json`：最终 FD 审计。

完整梯度目录早期的 `completion-review.json` 在 FD 前生成；精度结论以最后一项
为准。上述任务均已释放资源；批分配末尾的自取消用于回收资源，科学计算步骤已
成功完成。实验输入、全部位移点和原始 HF 重算前后的能量可由归档继续复核。
