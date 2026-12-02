# 自旋翻转（spin-forbidden）反应动力学：SPINKS 所需 ORCA 计算的覆盖情况与工作计划

2026-12-02。本文是调研和计划，**没有改任何模块代码**。

对照对象是 SPINKS：Barzinmehr, Okafor, Pinto, Bellert, *J. Chem. Theory Comput.* 2026，
doi:10.1021/acs.jctc.6c01615。PDF 在 `~/vibeqc/papers/spin-inversion/`，本次只读了正文，
**没有读 SI**。另外参考了三样东西：

* SPINKS 仓库 `github.com/Hamed-Barzinmehr/SPINKS`，看了 README、LICENSE、Mn 例子的
  ORCA 模板；
* NAST 仓库 `github.com/svarganov/NAST`（MIT），读了 `doc/NAST_Manual_v2.pdf` 的
  §2、§7.1、§8；
* 本仓库 `main`（55e1ce5），以及 `barw-dev` 里的 GPU4PySCF 1.8.1 / PySCF 2.13.0 /
  pyscf-properties 0.1.0 / geomeTRIC 1.1，和 `$PSCRATCH/g4pver/1.9.2`。

标记沿用 KT §0：`[V]` 表示读源码或运行确认过；`[?]` 表示推断，不能作为依据。

---

## 0. 结论

1. **SPINKS 里花时间的电子结构计算，本仓库基本都已具备，而且大多在 GPU 上。**
   * 两个自旋态的几何优化、解析 Hessian 和频率/热化学，都已有 RKS/UKS 版本，DF 和
     开壳层 Hessian 也有 Electrolites 的加速。
   * MECP 处两个态的梯度和 Hessian 同样已有。SPINKS 在这里用 ORCA 的
     `SurfCrossNumFreq` 做数值 Hessian，每个态要 6N 次梯度；我们直接用解析 Hessian。
   * ROHF/UHF 参考、Pipek–Mezey 定域化（`lo_gpu`）和 ROHF 轨道上的 CASCI
     （`casscf_gpu` + `fci_gpu`）也都已有。
2. **真正缺的是三块，外加一些胶水代码。**
   * **(a) 不同自旋态之间的 MECP 优化器**（n−1 交叉缝）。GPU4PySCF 的
     `nac/mecp.py` 只做同自旋 TDDFT 态的锥形交叉（n−2）；`'n-1'` 分支在 1.8.1
     和 1.9.2 里都直接 `raise NotImplementedError` `[V]`。
   * **(b) 旋轨耦合（SOC）。** 需要 Breit–Pauli SOMF 有效单电子算符，以及不同 S 的
     CASCI 态之间的自旋张量跃迁密度，最后得到 M_S 分辨的 SOC 矩阵。整个 PySCF/GPU4PySCF
     栈里**没有任何 CASCI–SOC 代码**。现成的只有：pyscf-properties 的 g 张量 / ZFS
     模块里 CPU 上的 SOMF（精确四中心）和 AMFI，以及 libcint 的 `int1e_pnucxp`、
     `int2e_p1vxp1`、`int3c2e_pvxp1` 积分 `[V]`。
   * **(c) 非绝热统计理论的后处理**，即 NAST/effhess 的那一套：有效 Hessian、反应坐标
     约化质量、Landau–Zener/弱耦合（Airy）概率、直接计数加经典转子的态密度、k(E)、
     k(T)。这部分纯属 CPU 上的 numpy 计算，栈里完全没有。
3. **SOC 和动力学后处理不依赖 MECP 优化器，可以先在固定几何上做通、验完。**
   SPINKS 自己也在 Varganov 已发表的 rubredoxin MECP 几何上做过同样的对照，这样可以把
   几何差异和电子结构差异分开。关键路径是
   **SI2（MECP）→ SI5（MECP 振动数据）→ SI6（整条流程）**。SI1（动力学）和
   SI3（SOC）与它并行。
4. **许可证限制了能复用什么。**
   * SPINKS 的 LICENSE 是 "All rights reserved"：只允许私人、内部、研究用途，不允许
     再分发。所以**一行代码都不能抄进本仓库**；这个仓库在 GitHub 上，可能是公开的。
     它的输出数据也只放在 `$PSCRATCH`，不进仓库。
   * NAST、effhess、pyMECP 是 MIT，可以直接当 oracle 跑；要移植的话，保留它们的版权声明即可。
5. **GPU 的收益集中在两处：MECP 优化和 MECP Hessian。** 前者每步要算两个态的梯度；
   后者 ORCA 是数值的，我们是解析的。SOC 只在一个几何上算一次，CAS(2,2) 的成本
   几乎全在 SOMF 积分上，先用 CPU（libcint）做对，profile 之后再决定要不要写 GPU
   kernel（SI7）。

---

## 1. SPINKS 实际跑了哪些 ORCA 计算

论文 Figure 1、"Materials and Methods" 和 Steps 1–12；模板来自仓库
`examples/Spin_Inversion_Mn_byp_Br_CO3_zero_singlet_triplet/step1_orca_input_templates.txt`。
表中的 ORCA 关键词：前三行和 `SurfCrossNumFreq`、`Engrad` 是逐字读到的；Step 2 那几行
来自对 SPINKS 脚本的转述，**没有逐字核对** `[?]`。

| SPINKS 步骤 | ORCA 作业 | 关键词 | SPINKS 从输出取什么 |
|---|---|---|---|
| 1 极小点 | 两个自旋态各做 Opt+Freq（论文 B3LYP-D3/def2-TZVP；脚本默认 PBE/def2-TZVP） | `! {method} {basis} TightSCF SlowConv Opt Freq`，`%scf MaxIter 1500 SOSCFStart 0.01 LevelShift 0.5` | 能量、频率、ZPE、转动常数；按 E+ZPE 定参考态 |
| 1 插值扫描 | 两态各做单点，在两极小点之间做 10 点笛卡尔线性插值 | `! {method} {basis} TightSCF SlowConv` | 能隙最小的点作为 MECP 初猜 |
| 1 MECP | `SurfCrossOpt`（Harvey 型） | `%mecp Mult {mult_other} end` | MECP 几何 |
| 2 轨道 | 在 MECP 上对高自旋态做 **HF 层次**的 ROHF，以及 UHF+UNO | `! ROHF {basis}`、`! UHF {basis} UNO` `[?]` | SOMO（默认活性空间）；或 UNO 占据数给出的更大活性空间 |
| 2 定域化 | SOMO 的 Pipek–Mezey 定域化和 Mulliken 布居 | — | 只用于分析（判断金属中心性） |
| 2 SOC | 在 ROHF 轨道上做 CASSCF(NoIter)，即 CASCI；SOMF 型 SOC，QDPT | `%rel SOCType 3; SOCFlags 1,4,3,0; SOCMaxCenter 4`，`%casscf maxiter 1 … rel dosoc true end` `[?]` | M_S 分辨的 SOC 矩阵元（实部和虚部） |
| 3 梯度 | MECP 上两态各做 Engrad | `Engrad` | g₁、g₂ |
| 5 Hessian | MECP 上两态各做数值 Hessian | `SurfCrossNumFreq` | H₁、H₂；MECP 的转动常数和对称数 |
| 4, 6–12 | 无 ORCA 计算 | — | 有效 Hessian、μ⊥、LZ/WC、DOS、k(E)、k(T)、报告、NAST 输入 |

**验证时要匹配的设置。** 这三条都要在我们自己的 ORCA 输出里确认 `[?]`：

* ORCA 的 `B3LYP` 用 VWN5。PySCF 2.13 的 `'B3LYP'` 是 libxc 402，即 VWN-RPA，与
  Gaussian 相同 `[V]`（`pyscf/dft/libxc.py:171`）。要对上 ORCA 就用 `'B3LYP5'`。
* ORCA 的 `D3` 等于 D3BJ。
* ORCA 5/6 对杂化泛函默认开启 RIJCOSX。

---

## 2. 覆盖图：每个计算在 GPU4PySCF + Electrolites 里的状态

`G:` 指 `barw-dev` 里的 GPU4PySCF 1.8.1；`P:` 指 PySCF 2.13.0；`E:` 指本仓库。

| 计算 | 状态 | 现有模块（全部 `[V]`） | 备注 |
|---|---|---|---|
| 两自旋态 SCF（RKS/UKS，DF 或直接） | ✅ GPU | G `dft/rks.py`、`uks.py`；E `patch_all()`（`fastjk`、`fastk`、`fastxc`、`fastdf`…） | 过渡金属体系的 SCF 收敛靠 level shift、Newton，以及用 E `stability`（覆盖 UHF/UKS 内部和外部不稳定性）确认是最低解 |
| D3(BJ) 能量、梯度、Hessian | ✅ | G `grad/dispersion.py`、`hessian/dispersion.py` | 走 pyscf-dispersion |
| 几何优化 | ✅ GPU | G `geomopt/`；P `geomopt/geometric_solver.py` + geomeTRIC 1.1 | |
| 极小点解析 Hessian、频率、ZPE、转动常数、对称数 | ✅ GPU | G `hessian/rks.py`、`uks.py`；E `fastxchess`、`fastdfhess*`、`_dfhessip_u`（`docs/OPENSHELL_HESSIAN.md`）；P `hessian/thermo.py`（`harmonic_analysis`、`rotation_const`、`rotational_symmetry_number`） | ROHF/ROKS Hessian 上游给出错误结果，E `guards` 让它直接报错，所以用 UKS（ORCA 对 mult>1 的默认也是 UKS） |
| 插值扫描单点 | ✅ | scanner | 胶水 |
| **MECP 优化（不同自旋，n−1）** | ❌ | G `nac/mecp.py` 只有 TDDFT 的 n−2（Bearpark–Robb–Schlegel）；geomeTRIC 1.1 有罚函数 MECI 引擎 `ConicalIntersection`，可以接自定义引擎（`geometric/prepare.py:89-118`），但它注明"未用 customengine 测试过" | → **SI2** |
| MECP 处两态梯度 | ✅ GPU | G RKS/UKS 梯度；E `fastgrad`、`fastdfgrad`；ROKS 用 E `rohf_grad` | |
| MECP 处两态 Hessian | ✅ GPU，且比 SPINKS 好 | 同"极小点"一行 | 解析 Hessian 在非驻点上同样成立；ORCA 每个态要 6N 次梯度 |
| HF 层次 ROHF、UHF | ✅ GPU | G `scf/rohf.py`、`uhf.py` | |
| UNO（UHF 自然轨道）及其占据数分析 | ◐ | P `mcscf/addons.py:311` `make_natural_orbitals` | 胶水 |
| SOMO 的 PM 定域化、Mulliken 布居 | ✅ GPU | E `lo_gpu`（`PipekMezey`，可选 `pop_method`） | 只用于分析 |
| ROHF 轨道上的 CASCI，两个自旋多重度 | ✅ GPU | E `casscf_gpu.CASCI`、`fci_gpu`；`tests/test_casscf_gpu.py` 用过 ROHF 参考（O₂ 三重态） | 两个多重度要放在同一组轨道上（不需要双正交化）；低自旋态用 `fix_spin_` 或 `spin=` |
| **SOMF 算符 h^SO（AO，3 个分量）** | ❌ GPU / ◐ CPU | pyscf-properties `prop/gtensor/uhf.py` 的 SOMF（`get_jk` 用 `direct_mapdm` 算精确四中心 `int2e_p1vxp1`）、AMFI、Koseki 有效电荷；libcint 有 `int1e_pnucxp`、`int2e_p1vxp1`、`int3c2e_pvxp1` | → **SI3** |
| **不同 S 的 CASCI 态之间的自旋张量 TDM、M_S 分辨 SOC 矩阵** | ❌ | P `fci` 只有同 (nα, nβ) 扇区的 `trans_rdm1s` | → **SI3**（取共同 M 扇区，再用 Wigner–Eckart 定理，见 §3.2） |
| 有效 Hessian、投影、μ⊥、MECP 横向频率 | ❌ | — | → **SI1**（NAST effhess 公式 7.1–7.4） |
| LZ/WC、DOS、k(E)、k(T)、WC 截断、按 M_S 分通道 | ❌ | — | → **SI1**（NAST 公式 2.1–2.13） |
| 流程编排、报告、导出 NAST 输入 | ❌ | — | → **SI6** |
| 4d/5d 金属的 SO-ECP（超出 SPINKS 范围） | ❌ | P 有 `ECPso` 积分（`gto/moleintor.py:472`）；G 有标量 ECP | → SI8 |

---

## 3. 三个缺口的技术要点

### 3.1 MECP（n−1）

* **算法：Harvey 有效梯度 + BFGS。** 参考 Harvey 等人 TCA 1998，ORCA `SurfCrossOpt` 和
  NAST pyMECP 都是这一类。
  * 有效梯度：G = (E₁−E₂)·x̂ + [g₁ − (g₁·x̂)x̂]，其中 x̂ = (g₁−g₂)/|g₁−g₂|。
  * 收敛标准有四项：能隙、有效梯度的 RMS 和最大值、步长的 RMS 和最大值。按 ORCA 的
    默认值设，保证几何能对得上。
  * GPU4PySCF 的 n−2 代码把平均能量和**不一致**的有效梯度一起交给 geomeTRIC，信赖域
    逻辑会因此出问题。所以 n−1 不走这条路，自己写 BFGS（pyMECP 也是这样做的）。
* **两个态各用一个 SCF scanner。** 每步沿用上一步的轨道作为初猜，必要时做一次
  stability 检查，并监控 ⟨S²⟩，防止 UKS 解跳到别的态。
* **两态的梯度互相独立，可以放在同一节点的两张 GPU 上并行。** 注意 srun step 要在
  step 内设置 `CUDA_VISIBLE_DEVICES`。
* **备选路线：geomeTRIC 的罚函数 MECI**（Levine–Coe–Martínez 2008）。它的目标函数
  和梯度是一致的，收敛稳；但停下来的点离真正的交叉缝还有一个与 σ、α 有关的小能隙，
  适合当初猜或交叉检查。
* **接口：** 在 `features.register` 登记一个 inverse check，断言上游 `nac/mecp.py` 的
  `'n-1'` 仍然报错。上游哪天实现了，我们会知道。

### 3.2 SOC（SOMF + CASCI）

* **算符。** h^SO = h¹ᵉ（`int1e_pnucxp`，乘 α²/2）+ 双电子平均场项。平均场项有三种做法：
  * 精确四中心 SOMF：直接用 pyscf-properties 的 `get_jk`。CPU 上 O(N⁴)，
    只用作 oracle。
  * **RI-J + 单中心交换（1X）**：库仑部分用 `int3c2e_pvxp1` 加 `int2c2e` 的 Cholesky
    分解；交换部分只保留同一原子上的四中心块。这应该就是 ORCA 默认的 SOMF(1X)。
    `SOCFlags 1,4,3,0` 的确切含义要对照 ORCA 手册 `[?]`。
  * AMFI：可选。

  平均场用哪个密度（ROHF 还是 CASCI 的态平均密度），要和 ORCA 一致 `[?]`。
* **跃迁矩阵元。** 闭壳层核心对三重态（自旋张量）TDM 没有贡献，所以只需活性空间里的
  一阶自旋张量 TDM。具体做法：
  * 两个态都取 M = min(S, S′) 的共同扇区，用 `trans_rdm1s` 得到
    T^(1,0) ∝ γ^αα − γ^ββ；
  * 再用 Wigner–Eckart 得到全部 (M, M′) 分量。
  * 对需要的情形，Clebsch–Gordan 系数 ⟨S′M|1 0; S M⟩ 都不为零：S/T（0→1）、T/Q（1→2）、
    D/Q（½→3/2）、Q/S（3/2→5/2）。ΔS = 0 且 M = 0 时系数为零，但 MECP 用不到这种情形。
* **输出。** 复数矩阵 ⟨S M|H_SO|S′ M′⟩，相位约定与 ORCA 对齐（SPINKS Table 3 给出了
  实部和虚部）。由它得到 SOC_eff（式 1）、SOC_int（式 2，±M 合并）和 M_S-specific
  （式 3）。
* **活性空间。** 默认用 ROHF 的 SOMO，即 CAS(n_SOMO, n_SOMO)；可选按 UNO 占据数阈值
  选。PM 定域化和 Mulliken 布居只用于报告。
* **对 SOC 精度的预期。** SPINKS 自己的结果表明 SOC 对几何和程序都非常敏感：在同一个
  rubredoxin 几何上，ORCA 给 30.88 cm⁻¹，GAMESS 给 156.81 cm⁻¹。所以验收只针对
  **同一几何、同一组设置**下的 ORCA，而不是文献数值。

### 3.3 非绝热统计动力学（纯 CPU）

NAST 手册给出了全部公式 `[V]`：

* **有效 Hessian：** H_eff = (|g₁|H₂ ± |g₂|H₁)/(|g₁| ± |g₂|)。"+" 用于 peaked 交叉，
  "−" 用于 sloped 交叉。
* **投影：** 在质量加权空间里投掉平动、转动和反应坐标（RC）。RC 单独做投影
  P_rc H P_rc，其本征矢回到笛卡尔坐标后给出 μ⊥ = 1/(kᵀk)。
* **态密度：**
  * 振动部分用 1 cm⁻¹ 网格上的直接计数；
  * 转动部分用经典不对称陀螺，ρ_rot = 4√(2E)/ℏ³ · √(I_A I_B I_C)；
  * 两者卷积得到转振态密度。
* **跃迁概率：**
  * LZ 双通过：P = 2p − p²；
  * WC 用 Airy 函数（`scipy.special.airy`）；
  * WC 的值一旦 ≥ 1，从该点起截断为零。
* **速率：** k(E) = σN_X(E)/(hρ_R(E))，其中 N_X = ∫ρ_X(E−ε)P(ε)dε。k(T) 对 N_X 做
  Boltzmann 平均，Q_R 由 ρ_R 积分得到。
* **反应路径简并度 σ：** 由 σ_R、σ_X 和手性异构体数决定（Fernández-Ramos 2007）。

**还不清楚、要靠 SI 补的地方：**

* SPINKS 报告的 "λ = 0.9800"。用 Table 4 的 |Δg| 和 ḡ 反推，|g₁|/(|g₁|+|g₂|) ≈ 0.91，
  对不上 0.98，所以 λ 的定义要看 SI Part S2 §4.4.9。
* 反应坐标候选向量的选法（§4.5、§4.6）。
* |Δg| 是否是投影到 RC 上之后的量。

---

## 4. 工作包

体量用相对尺度：S < M < L。"依赖"一栏分成新工作包和现有模块两部分。

| ID | 内容 | 依赖：新工作包 | 依赖：现有模块 | 验收（oracle） | 体量 |
|---|---|---|---|---|---|
| **SI0** | **建 oracle。** 用 ORCA 6.1.1（`/global/common/software/m4787/orca_6_1_1_…`）按 SPINKS 模板，把 fac-[Mn(bpy)(CO)₃Br]（S/T）和 [Fe(SCH₃)₄]²⁻（T/Q）的全链跑一遍：Opt+Freq ×2、`SurfCrossOpt`、`SurfCrossNumFreq` ×2、Engrad ×2、ROHF、UHF UNO、CASSCF-NoIter+SOC。编译 NAST/effhess（Fortran；手册警告 gfortran 配 MKL ≥ 2019.3 会出假虚频，要选对工具链）。确认 §1 里三条设置。数据放 `$PSCRATCH/spin_crossing/`。按 FEATURE_TARGETS 规则 1，记下 ORCA 用整节点 128 核时的耗时，作为 CPU 基线 | 无 | — | 能跑通，并把关键数值和 SPINKS Table 4 对一下量级（ORCA 5.0.4 与 6.1.1 之间允许有差） | S |
| **SI1** | **动力学核心** `electrolites/isc/kinetics.py`（暂定名）。从公式独立实现：有效 Hessian 和投影、μ⊥、横向频率、ZPE 修正势垒、能量和速度网格、LZ（单通过/双通过）、WC 及截断、直接计数 DOS 与转子卷积、k(E)、k(T)、三种 SOC 表示及按 M_S 分通道。读写 NAST 输入格式 | 无（数值输入可以先手填） | P `hessian/thermo.py`（转动惯量、对称数） | ① 同一份输入与 NAST 二进制逐项比较，相对差 < 1e-6；② 用 SPINKS 公开的 Mn 例子数据复现 Table 1/2（P 的 Δ < 0.001%，k 舍入后相同）；③ effhess 与本实现对同一组 H/g 给出相同的频率和 μ⊥ | M |
| **SI2** | **n−1 MECP 优化器** `electrolites/mecp.py`。两态 scanner、Harvey 有效梯度、BFGS 加步长控制、ORCA 式收敛判据、断点续算；可选 geomeTRIC 罚函数路线；可选两态在两张 GPU 上并行；在 `features.register` 登记 | 无 | G RKS/UKS 梯度 scanner、`geomopt`；E `rohf_grad`、`stability`、`patch_all()` | 与 ORCA `SurfCrossOpt`（同泛函、同基组、同 D3、匹配格点和 RI 设置）比较：几何 RMSD < 0.005 Å，E_X 差 < 0.1 kcal/mol；再加 NAST 手册里的 Fe(II)-卟啉 T/Q 例子（B3LYP/def2-SVP） | M |
| **SI3** | **SOC 模块** `electrolites/soc.py`。① h^SO 的三种做法：精确 SOMF、RI-SOMF(1X)、可选 AMFI；② 共同 M 扇区的自旋张量 TDM 加 Wigner–Eckart，得到完整的 M_S 分辨复矩阵；③ 从 SOMO 或 UNO 选活性空间，接 `casscf_gpu.CASCI`；④ 输出 SOC_eff、SOC_int 和按 M_S 分的值 | 无（在 SI0 的 ORCA MECP 几何上开发） | E `casscf_gpu`、`fci_gpu`、`lo_gpu`；G `scf/rohf.py`、`uhf.py`；P `mcscf/addons.py`、`fci`；pyscf-properties gtensor（作 oracle） | ① 同一几何上与 ORCA CASSCF-NoIter SOC 比较，Mn 例子每个 SOCME 的模差 < 0.1 cm⁻¹ 或 < 1 %，Fe 两个例子同样要求；② 精确 SOMF 与 1X 版本之差和 ORCA 不同 SOCFlags 之间的差一致；③ 单原子或双原子的解析检验，比如原子 ³P 多重态的 SOC 分裂（单电子部分） | M–L（风险最高的是对齐 ORCA 的约定） |
| **SI4** | **Step 1 驱动。** 两态优化、Hessian、thermo，按 E+ZPE 选参考态；插值扫描找 MECP 初猜；过渡金属 SCF 的稳健化（level shift、SOSCF、stability、⟨S²⟩ 监控） | 无 | G `geomopt`、`hessian`；E `patch_all()`、`stability`、`fastxchess`、`fastdfhess*` | 与 SI0 的 ORCA 极小点比较：频率差 < 5 cm⁻¹，ZPE 差 < 0.1 kcal/mol | S |
| **SI5** | **MECP 振动数据。** 在 MECP 上算两态梯度和解析 Hessian，交给 SI1 的有效 Hessian | SI1、SI2 | G RKS/UKS Hessian；E Hessian 加速模块 | 与 ORCA `SurfCrossNumFreq` 加 effhess 比较：μ⊥ 差 < 0.5 %，横向频率差 < 5 cm⁻¹ | S |
| **SI6** | **整条流程** `electrolites/isc/workflow.py`（暂定名）。从初始几何到 k(T) 的十二步、每步断点、文本报告、可选作图（每个面板一个文件）、导出 NAST 输入 | SI1–SI5 | — | Mn、Fe 两个例子端到端：k(T) 与"ORCA + NAST"链的结果在电子结构差异范围内一致；另报告 GPU 与 ORCA 128 核的墙钟时间对比 | M |
| **SI7** | **（可选）SOC 积分上 GPU。** RI-SOMF 的 `int3c2e_pvxp1` kernel（走 E `codegen`，或复用 G `int3c2e` 的导数类），单中心部分留在 CPU。**先 profile 再做**（`profile-dont-declare-a-perf-gap-unexplained`） | SI3 | E `codegen`、`_j3c*` | 与 libcint 的差 < 1e-12；在至少两种体系上测加速比（一个闭壳层有机分子，一个开壳层过渡金属配合物） | M–L |
| **SI8** | **（超出 SPINKS，可选）** ① 用 DLPNO-CCSD(T) 单点修正 E_X 和反应物能量（`dlpno-gpu` 分支）；② 更大的 CAS 或 NEVPT2 校正态能（E `nevpt2_gpu`），以及 SA-CASSCF 轨道；③ 4d/5d 的 SO-ECP（`ECPso`）；④ 隧穿和 KIE（SPINKS 列为未来工作），磁场效应（NAST 2.0） | SI6 | 视具体项而定 | 逐项另定 | — |

---

## 5. 依赖图

```
现有：G RKS/UKS SCF·梯度·Hessian, geomopt │ E patch_all, stability, rohf_grad,
      casscf_gpu/fci_gpu, lo_gpu, Hessian 加速 │ P thermo, fci, pyscf-properties SOMF
                 │
   ┌─────────────┼───────────────────────┬──────────────────┐
   ▼             ▼                       ▼                  ▼
 SI0 oracle   SI4 Step-1 驱动         SI2 n−1 MECP       SI3 SOC
 (ORCA+NAST)      │                       │                 │  └──► SI7 GPU SOC 积分（可选）
   │  验证 ───────┼──────────────► (验证 SI1–SI5)            │
   ▼              │                       ▼                 │
 SI1 动力学核心 ──┼────────────────────► SI5 MECP 振动数据   │
   │              │                       │                 │
   └──────────────┴───────────────────────┴─────────────────┴──► SI6 端到端流程 ──► SI8 扩展
```

* **关键路径：** SI2 → SI5 → SI6。
* **可以马上并行开始：** SI0、SI1、SI3、SI4。SI1 和 SI3 先在 SI0 产出的 ORCA MECP
  几何上开发，不必等 SI2。
* **对现有模块的唯一硬依赖是 `casscf_gpu.CASCI` 接 ROHF 参考。** 已有测试，但只测过
  O₂ 三重态；要补上"同一组 ROHF 轨道上两个多重度"和过渡金属基组这两种情形。

---

## 6. 验证与基准体系

* **体系。** 满足"至少两种尺寸、两类体系"的泛化要求
  （`optimization-must-generalize-across-systems`）：
  1. fac-[Mn(bpy)(CO)₃Br]：S/T，26 原子，低自旋态是闭壳层（RKS 对 UKS）；
  2. [Fe(SCH₃)₄]²⁻ T/Q 和 [Fe(SCH₃)₄]⁻ Q/S：两态都是开壳层，有 Varganov 已发表的
     MECP 几何可用；
  3. [Ni(OAc)]⁺ D/Q：半整数自旋，用来检验 Wigner–Eckart 和式 2 的 ±M 合并；
  4. Fe(II)-卟啉 T/Q：NAST pyMECP 对 ORCA 的例子，用来检验 MECP；
  5. 从 `benchmarks/molecules/tmc_cases.txt` 取一个 100 原子以上的开壳层配合物，用来
     测 GPU 优势（ORCA 数值 Hessian 在这个尺寸下要上千次梯度）。
* **两个版本都要过。** 新模块在 GPU4PySCF 1.8.1（`barw-dev`）和 1.9.2（
  `port/gpu4pyscf-1.9.2`）上都要通过。新的 kernel 调用一律经过 `compat`。
* **先对再快**（FEATURE_TARGETS 规则 2）。SI1–SI3 先全部过 oracle，之后才报任何耗时。

---

## 7. 待定事项（不阻塞 SI0、SI1、SI3 开工）

1. 范围只做到与 SPINKS 对齐（SI0–SI6），还是包括 SI8 的扩展。
2. 动力学和流程代码放在 `electrolites/isc/` 子包里，还是另起仓库。本文默认放在
   Electrolites 里。
3. SOC 的默认做法：建议默认用与 ORCA 对齐的 RI-SOMF(1X)，精确 SOMF 作为选项。

---

## 8. 需要的文献

**P0：实现正确性直接依赖这些**

1. SPINKS 的 SI，Part S1 和 Part S2（doi:10.1021/acs.jctc.6c01615）。λ、RC 选择、
   ZPE 处理、ORCA 输入，以及 11 个体系的全部数值都在里面。
2. F. Neese, *J. Chem. Phys.* **2005**, 122, 034107（SOMF）。
3. J. N. Harvey, M. Aschi, H. Schwarz, W. Koch, *Theor. Chem. Acc.* **1998**, 99, 95（MECP 算法）。
4. M. Rooein, S. A. Varganov, *Mol. Phys.* **2023**, 121, e2164654（M_S 分辨的 SOC 与速率）。
5. V. D. Dergachev 等, *Top. Curr. Chem.* **2022**, 380, 15（NAST）。
6. ORCA 6 手册中 `%rel`（SOCType/SOCFlags/SOCMaxCenter）、CASSCF+SOC、
   `SurfCrossOpt`/`SurfCrossNumFreq` 三节。

**P1：验证或可选路线用**

7. M. J. Bearpark, M. A. Robb, H. B. Schlegel, *Chem. Phys. Lett.* **1994**, 223, 269。
8. E. I. Dashevskaya, E. E. Nikitin, H.-J. Troe, *Z. Phys. Chem.* **2018**, 232, 311（WC/Airy）。
9. G. E. DePolo, D. S. Kaliakin, S. A. Varganov, *J. Phys. Chem. A* **2016**, 120, 8691，
   **连同 SI**（rubredoxin 的 MECP 几何）。
10. A. O. Lykhin 等, *Int. J. Quantum Chem.* **2016**, 116, 750。
11. A. Fernández-Ramos 等, *Theor. Chem. Acc.* **2007**, 118, 813（对称数）。
12. B. G. Levine, J. D. Coe, T. J. Martínez, *J. Phys. Chem. B* **2008**, 112, 405
    （只在走 geomeTRIC 罚函数路线时需要）。
13. B. A. Hess, C. M. Marian, U. Wahlgren, O. Gropen, *Chem. Phys. Lett.* **1996**, 251, 365
    （只在做 AMFI 时需要）。

NAST 手册 v2 在 NAST 仓库的 `doc/` 里，可以直接取，不必下载。
