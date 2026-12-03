# 自旋翻转（spin-forbidden）反应动力学：SPINKS 所需 ORCA 计算的覆盖情况与工作计划

2026-12-02 初稿（c863de5），同日更新：SI1、SI2、SI3 的核心已实现并验证（§0.1、§4.1），
SPINKS 和 NAST 的几处问题见 §0.2。

对照对象是 SPINKS：Barzinmehr, Okafor, Pinto, Bellert, *J. Chem. Theory Comput.* 2026，
doi:10.1021/acs.jctc.6c01615。PDF 和 SI（Part S1、S2）在 `~/vibeqc/papers/spin-inversion/`，
§8 的 P0 文献也都在那里。另外参考了三样东西：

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

### 0.1 已完成（分支 `plan/spin-crossing`，代码在 `electrolites/isc/`）

| 模块 | 内容 | 验证 `[V]` |
|---|---|---|
| `kinetics.py`（SI1） | LZ/WC 概率、转振态密度、N(E)、k(E)、k(T)、三种 SOC 表示 | `vib='nast', parity='nast'` 与 NAST（全精度输出编译）逐项一致：ρ、P、k(E)、k(T) 最大相对差 1e-11（WC 的 Airy 实现差异），k(T) 3e-14；SPINKS Mn 例子同样。闭式检验：直接计数 = 穷举，Laplace 变换 = 谐振子配分函数，ρ_rot 积分 = 经典 Q_rot，LZ/WC = 物理形式，P≡1 时 = TST |
| `seam.py`（SI1） | Lagrange 有效 Hessian、反应坐标约化质量、|Δg|、ḡ、横向频率、主转动惯量 | H_eff = 交叉缝上 E₁ 的曲率（二次模型面 + Richardson，1e-13）；用 SPINKS 的权重、常数 5140.48 和质量表，Mn 例子 76 个横向频率差 4e-8（= NAST 输入的打印位数），μ、|Δg|、ḡ 差 1e-15 |
| `soc.py`（SI3） | SOMF 算符（exact / RI-SOMF(1X) / 1e）；CASCI 态间 M_S 分辨复矩阵；CASCI 走 `casscf_gpu` + `fci_gpu`；活性空间：ROHF SOMO、UHF 自然轨道（UNO）、AVAS（金属 d 壳层）或手给；`sa_casscf`：两个自旋各一个态的 SA-CASSCF 轨道（SI8 ②）；4d/5d 的 SO-ECP | 与 ORCA 6.1.1（先 ROHF，再 MORead + CASSCF maxiter 1）比较：CH₂ S/T、C1 H₂CO S/T、C1 H₂CN D/Q、C₂H₄ T/五重态，三种算符，每个复矩阵元差 ≤ 1e-3 cm⁻¹（ORCA 只打印三位小数），相位只差一个整体符号；**收敛的 SA-CASSCF**（ORCA 同一输入去掉 maxiter 1）：CH₂、H₂CN 平均能量差 ≤ 8e-10 Eh，每个矩阵元差 ≤ 4e-4 cm⁻¹；SO-ECP（物理检验）：Br、I 的 ²P 分裂在实验值 10 % 以内，J = 3/2 在下 |
| `somf_gpu.py`（SI7） | exact SOMF 的 J/K（`int2e_p1vxp1`）作一次 GPU4PySCF J/K：原基组加一组笛卡尔导数基（同指数的 l−1、l+1 壳层） | 与 libcint 相对差 1e-13；rubredoxin 位点（389 AO）63 s → 16 s；200 AO 起默认上 GPU |
| `mecp.py`（SI2） | n−1 MECP：gap 方向 Newton + 切空间 BFGS（SQP 形式的 Harvey 梯度），PySCF/GPU4PySCF scanner | CH₂ RHF/UHF def2-SVP：9 步收敛到 gap 1e-12；C–H、∠HCH 与 ORCA `SurfCrossOpt TightOpt` 差 2e-5 Å、0.004°；GPU4PySCF 与 CPU 差 4e-8 bohr |
| `nast_io.py`、`orca_io.py` | NAST 输入/输出表，ORCA `.hess`、`.engrad`、SOC 表 | 上述测试里用到 |
| `electronic.py`（SI4） | 方法/态的描述（ORCA B3LYP = `b3lyp5`，D3 = `d3bj`，def2 ECP 只给 Z > 36）；稳健 SCF（DIIS → level shift 0.5 → Newton，内部不稳定自动重启，RHF→UHF 外部不稳定只记录）；ORCA `TightOpt` 判据的 geomeTRIC 优化；带格点响应的解析 Hessian（§0.2 第 7 条）；点群和对称数；Kabsch 对齐 | CH₂ HF/def2-SVP 两个极小点与 ORCA 6.1.1 `TightOpt Freq`：E 差 6e-11 Eh，频率差 ≤ 0.05 cm⁻¹；Mn(CO)₅Br 单重态极小点与 SPINKS 的 ORCA 5.0.4：几何 RMSD 0.0014 Å，78 个频率最大差 0.9 cm⁻¹，ZPE 差 4 cm⁻¹ |
| `workflow.py`（SI5、SI6） | 整条链：两态极小点（虚频沿模式走开再优化）→ 插值扫描 → MECP（可加多个初猜取最低；交叉缝上的鞍点沿虚频模式走开再优化）→ MECP 上两态解析 g/H 与交叉缝分析 → ROHF + CAS SOC → k(T)。每步按输入指纹断点续算，MECP 步内也可续算；`report.txt`、`results.json`、SPINKS 式的两份 NAST 输入；`python -m electrolites.isc.workflow input.json workdir [--plots]` | CH₂：MECP 与 ORCA `SurfCrossOpt` 差 5e-5 Å / 0.003°，MECP 横向频率与 `SurfCrossNumFreq` 差 0.56 cm⁻¹，μ、\|Δg\|、ḡ 相对差 ≤ 6e-7；导出的 NAST 输入交给 NAST 跑出的 k(T) 与我们 NAST 约定的 k(T) 差 4e-14；重跑不做任何 SCF；改温度只重算动力学；MECP 从断点续算。Mn(CO)₅Br 见 §4.2 |
| `active.py`（SI8） | 定数 AVAS：与 PySCF 同样的 minao 投影，双占块和空轨道块分别对角化，SOMO 总在活性空间（PySCF `openshell_option=3`）；按数目（n_occ, n_vir）或阈值选；`margin` = 截断处两侧的权重差；活性轨道的自然占据和所选原子轨道权重 | 阈值模式与 PySCF AVAS 同 CAS、同活性空间（RHF/ROHF，阈值 0.1/0.2/0.5，子空间奇异值 1 − 1e-8）；CH₂ 上流程的 CAS(N,N) NEVPT2 与手算（定数 AVAS + CASSCF + NEVPT2）差 < 1e-7 Eh |
| `zhu_nakamura.py`（SI8） | Zhu–Nakamura 概率，sloped（LZ 型）和 peaked（NT 型），移植自 NAST 的 `zn_*.f90`（MIT，保留版权声明）；线性模型（MECP 的 \|Δg\|、ḡ 给出的一维局部透热势，即 NAST 的 LZ/WC 公式背后的模型），所以流程的每次运行都有 k_ZN；线性模型的转折点用闭式解，相积分用 x = (1 − cos t)/2 换元后的 128 点 Gauss–Legendre（比格点搜索 + 自适应积分快 30 倍，差 < 1e-5）；`coupled_channel_sloped`：sloped 线性模型的精确数值解（重整化 Numerov 耦合通道，作参考） | 与 NAST（`zn = .true.`，手册的硫光气 T₁→S₀ 例子，4500 个格点）逐格点差 7.8e-9（用 NAST 的 Simpson 积分和它算出的 Stokes 相位，§0.2 第 13 条）；线性模型的绝热 a²、b² 等于 NAST LZ/WC 的透热参数（1e-8）；与精确耦合通道解、与 WC 的比较见 §4.5 |
| `plots.py`（SI6，可选） | 每个面板一个 PNG：插值扫描、MECP 收敛（能隙、能量各一张）、P(E)、Arrhenius 图 | CH₂ 测试里生成 |
| SI8 扩展（`kinetics.py`、`workflow.py`、`refine_dlpno.py`） | **磁场**：Zeeman 分裂的交叉（每个反应物分量走自己的交叉，按 Zeeman 布居平均；单通过 = NAST 2.0 的 LZM，双通过默认）；**同位素/KIE**：`Workflow.isotopologue` 用存下的 Hessian 换质量，重算频率、转动惯量、交叉缝分析和点群，不做电子结构；**单点修正**（`refine` 步）：`'nevpt2'`（各态自己的 CASSCF + SC-NEVPT2，活性空间 SOMO / AVAS / 手给）或 `'command'`（JSON 进出的任意程序，如 `refine_dlpno.py` 调 `dlpno-gpu` 分支的 DLPNO-CCSD(T0)），E_X 取两态在 MECP 上的平均；`refine_active='avas'` 在所有点、两个态上用同一个平衡的 CAS(N,N)，各态从自己的 ROHF/RHF 出发；**高水平 MECP**（`refine_mecp=True`，`mecp_refined` 步）：在平移的 DFT 面 E_s^DFT + δ_s 上找 MECP，δ_s 取当前点上高水平与 DFT 之差，迭代到高水平能隙 < `refine_mecp_tol_cm1`，之后交叉点分析、SOC、单点修正都在这个点上做；**Zhu–Nakamura**：k_ZN 与 k_LZ、k_WC 并列；**产物能级下限**：上坡交叉时产物最低能级（E + ZPE）以下的 LZ、WC、ZN 概率为零（§0.2 第 17 条）；CASSCF 不收敛或 MECP 上两态差超过 1000 cm⁻¹ 时在日志和报告里警告 | B = 0 双通过 = 有效耦合的 LZ（7.8e-15）；NAST LZM：B = 0 差 2.8e-15，B = 200 T 在模拟 NAST 第三个交叉的偏移后差 7.6e-15（第 12 条）；自身质量 KIE = 1（4e-16）；CD₂ 频率满足 Teller–Redlich 乘积规则（1e-8）；NEVPT2 与 ORCA 6.1.1 SC-NEVPT2（NoRI，不冻芯）差 3e-9 Eh（三重态）、1.4e-6（单重态）；AVAS 活性空间的 NEVPT2 与手算（AVAS + CASSCF + NEVPT2）差 2.5e-9 Eh；命令协议重算流程自己的 SCF 时能量差 5e-13、速率差 1e-9 |

测试：`tests/test_isc_{kinetics,seam,soc,mecp,workflow,gpu,zn}.py`。设 `NAST_EXE`（全精度 NAST）和
`SPINKS_EXAMPLES`（SPINKS 的 `examples/`）时另跑 NAST 对照和 SPINKS 例子对照；
GPU 部分需要 `module load cudatoolkit/12.9`。

### 0.2 对照 SPINKS 例子时发现的问题 `[V]`

用 SPINKS 仓库里 11 个例子的完整 ORCA 5.0.4 输出和 NAST 源码逐项复算，找到下面几处。
它们都会影响结果，所以我们的实现**不照搬**，而是在 parity 模式里保留复现能力。

1. **NAST（以及照搬它的 SPINKS）的振动态密度不是多模直接计数。** `vidos.f90` 对每个
   模只放它自己的泛音 k·ν_j，不同模之间的组合能级一个都没有；手册写的是"direct
   counting"。Mn 例子（78 个模）300 K 下 Q_vib = 31，谐振子应为 1.34×10⁷；
   ρ_vib(9746 cm⁻¹) = 1 /cm⁻¹，直接计数是 1.2×10²⁰。R 和 X 用的是同一种错误的 DOS，
   k(T) 里部分抵消：用 Beyer–Swinehart 计数后 Mn 的 k(T) 在 300 K 大 3.0 倍、350 K
   大 1.7 倍，k(E) 则差十几个数量级。NAST 手册 §8 里自己与 Harvey–Aschi 的低能
   k(E) 差别很大，原因很可能就是这个。**默认用直接计数**（网格 estep/100，Q_vib 与
   谐振子乘积差 3e-5）；`vib='nast'` 复现 NAST。
2. **参考态是高自旋时，SPINKS 的有效 Hessian 权重放反了。** 它固定用
   (|g_HS|·H_main + |g_LS|·H_other)/(|g_LS|+|g_HS|)，只有 main（参考态）是低自旋时
   才是 H_eff。11 个例子里有 4 个参考态是高自旋（Co(OAc)⁺、rubredoxin(1−) D/六重态、
   rubredoxin(2−) S/五重态和 T/五重态）：它们发表的频率都能用"放反的权重"复现到
   4e-8，正确的 H_eff 把最低的几个模移动 25–45%，Co 和 rubredoxin(2−) S/Q 的谱里还多出一个
   假虚频（被丢掉，所以模数也少一个）。rubredoxin(2−) T/Q 的 k_LZ(300 K) 因此差
   2 倍（直接计数 DOS）或 10%（NAST DOS）。我们用 Lagrange 形式
   H_eff = (1−λ)H₁ + λH₂，λ = g₁·Δg/|Δg|²，与态的标号无关；`weights='norm'` 给出
   SPINKS 的范数权重（槽位按梯度对应，不按参考态）。
3. **SPINKS 的 SOC 作业没有用 ROHF 轨道。** 它的输入是 `! ROHF ...` 加 `%casscf`，没有
   `MORead`：ORCA 于是不做 SCF（`HFTyp CASSCF`），直接在模型势初猜轨道上做
   CASCI（maxiter 1）。Mn 例子里，同一几何、同一基组，单独跑的 ROHF 三重态是
   −4552.9054 Eh，SOC 作业里 CAS(2,2) 三重态是 −4552.0146 Eh，高 0.89 Eh；对 ROHF
   SOMO 的 CAS(2,2) 三重态，两者本该相等。所以它发表的 SOC 值是初猜轨道上的值，
   无法用 ROHF 轨道复现。我们按论文描述的做法（ROHF 轨道上的 CASCI）实现，并用
   两步 ORCA 作业（ROHF → MORead CASCI）作 oracle。
4. **Mn 例子的 MECP 和后续梯度不是同一个单重态。** `SurfCrossOpt` 里的单重态是
   破缺对称 UKS（⟨S²⟩ = 0.40），而 Engrad/SurfCrossNumFreq 的单重态是闭壳层 RKS，
   高 1.2 mEh。于是在"MECP"上两态差 281 cm⁻¹，g_LS 和 H_LS 也不属于找到交叉的那个
   态，g₁、g₂ 不共线（这也是 Lagrange 权重与范数权重在 Mn 上差 0.1 cm⁻¹ 的原因）。
   我们的流程在 MECP 上沿用 MECP 优化的轨道，并检查能隙和 ⟨S²⟩（SI5/SI6）。
5. **其余：** rubredoxin(1−) D/六重态和 rubredoxin(2−) S/五重态 ΔS = 2，一阶 SOC 为零，
   SPINKS 照样输出了这两条通道（速率为零）；rubredoxin(0) S/五重态的横向谱里有
   −576 cm⁻¹ 的虚频，这个点不是交叉缝上的极小。SPINKS 的 I_A,I_B,I_C 由 ORCA 打印的
   转动常数（5 位有效数字）反推，相对误差 ~5e-5，我们直接从几何算。
6. **NAST 自身的约定**（parity 模式保留）：k(T) 不乘反应路径简并度，只有 k(E) 乘；
   WC 截断保留第一个 P > 1 的格点（SPINKS 从该格点起清零）；WC 公式里的 −2/3、−1/3
   是单精度常量；MECP 的转动 DOS 比网格少一个格点；`effective_number_of_states.out`
   打印的是 N/AUTOCM。
7. **DFT 解析 Hessian 的格点响应项：GPU4PySCF 有，但默认关闭；`isc/` 现在默认打开。**
   （此前这里写的"GPU4PySCF/PySCF 没有格点响应项"是错的。）GPU4PySCF 1.8.1 和 PySCF
   的 RKS/UKS Hessian 都实现了格点（点和 Becke 权重随原子移动）的二阶导数，开关是
   `hessobj.grid_response`，默认 `False`；Electrolites 的 `fastgridresp`（B9，
   `docs/README_fastgridresp.md`）已把其中最贵的 `get_d2weight_dAdB` 融合成 CUDA 核，
   `fastxchess` 在打开时退回原版路径。梯度同理：`grad.grid_response`，默认关。
   不打开时，Hessian 不是能量的二阶导：在默认 3 级格点上违反平移求和规则
   Σ_B H_AB = 0，误差集中在重原子的对角块上且近似各向同性——Mn(CO)₅Br 的 Br 块差
   1.88 Eh/bohr²，Mn 块 0.32，频率最多偏 274 cm⁻¹（HOBr 的 Br 块 0.24，偏 10 cm⁻¹）；
   加密格点后消失（5 级 0.15，7 级 0.003）。HF Hessian 不涉及格点。
   验证（`$PSCRATCH/spin_crossing/wf_dev/gridresp/`）：
   * HOBr，B3LYP5/def2-SVP，DF，3 级格点，`small_rho_cutoff=0`：打开后求和规则
     2.5e-9（RKS）/ 5e-9（UKS），与格点响应梯度的有限差分 Hessian 差 1.0e-5 / 2.8e-6，
     频率差 0.036 / 0.009 cm⁻¹。旧的求和规则修正（H_AA = −sym(Σ_{B≠A} H_AB)）差
     6e-5 / 8e-5；不带与带格点响应的梯度，其有限差分 Hessian 本身差 1.9e-4。
   * Mn(CO)₅Br（B3LYP5-D3BJ/def2-TZVP，run3 的两个极小点）：求和规则 1.88 → 8.6e-9；
     与求和规则修正相比，频率最大差 0.53 cm⁻¹（单重态）/ 1.31 cm⁻¹（三重态），ZPE 差
     0.9 / 0.6 cm⁻¹；单重态与 SPINKS 的 ORCA 频率最大差 1.01 cm⁻¹、平均 0.46（修正版
     0.92 / 0.45）。耗时 5.0 → 7.0 s（单重态）、7.8 → 10.1 s（三重态），多 30–40 %。
     整条链重跑（`run4_gr/`）的阈值只变 1.3 cm⁻¹，k(300 K) 变 5 %（§4.2）。
   * Ni(CH₃)(OH)(CO)⁺ 二重态/四重态极小点（UKS，def2-TZVP）对格点响应梯度的五点
     有限差分 Hessian：格点响应版本差 1.3e-4 / 3.1e-5（频率 0.42 / 0.15 cm⁻¹），求和
     规则修正差 7.0e-4 / 2.6e-4（2.9 / 1.5 cm⁻¹，ZPE 偏 5.6 / 2.4 cm⁻¹）（§4.3）。
   * 梯度的格点响应：Mn 单重态极小点上梯度差 3.7e-5 Eh/bohr（低于 `TightOpt` 的
     gmax 1e-4），耗时多 7 %；用它重新 `TightOpt` 几何只移动 0.0003 Å，能量差 1.5e-8 Eh。
     所以 `isc/` 的梯度（优化、MECP）维持 GPU4PySCF 默认，不打开。
   现在 `electronic.hessian(grid_response=True, sum_rule=False)` 是默认，
   `Spec.hessian_grid_response`（默认 `True`）和 `Spec.hessian_sum_rule`（默认
   `False`，旧修正）可改；改了这两项，极小点、MECP（跟踪鞍点时）和交叉点三步的指纹会变，
   需要重算。**2026-12-02 起整个仓库默认打开**（用户决定）：`patch_all()` 里的
   `gridresp_on` 让 GPU4PySCF 的 RKS/UKS Hessian 对象（DF、溶剂、QM/MM 继承）以
   `grid_response = True` 开始，`ELECTROLITES_GRID_RESPONSE=0` 恢复原默认
   （`docs/README_gridresp_on.md`）。为此把它的开销又压了一轮（`fastgridresp` 的 B9b：
   Becke 权重二阶导里对 cell 的求和改成一次 GEMM；B9c：Fock 导数的逐原子循环改成批量
   GEMM，批内中间量放在一块复用的工作区里）：整个 Hessian 带格点响应相对不带，penicillin V
   ×1.84 → ×1.30，Cu 大环 UKS ×1.57 → ×1.25，taxol ×1.27 → ×1.08。
8. **SPINKS 的 Mn(CO)₅Br 例子里，三重态"极小点"和 MECP 都是鞍点。** ORCA 自己的
   三重态 Hessian 有 −145.8 cm⁻¹ 虚频；MECP 处有效 Hessian 有一个横向虚频（ORCA
   −83.7 cm⁻¹，我们在同一几何上 −103），SPINKS 把它丢掉了。我们的流程沿虚频模式走开后：
   三重态极小点比该鞍点（在我们的方法下 8 步收敛，虚频 −144.9 cm⁻¹）低 3.5 kcal/mol；交叉缝极小比 ORCA 那个 MECP（在我们的方法下
   重新收敛后）低 4.0 kcal/mol（1402 cm⁻¹）。ZPE 校正后的阈值从 SPINKS 的 13100 cm⁻¹
   降到 11894 cm⁻¹，SOC 从 167 cm⁻¹ 变为 257 cm⁻¹（第 3 条）。300 K 下，NAST 约定的
   k_LZ 从 2.8e-15 s⁻¹ 变为 2.2e-12 s⁻¹，直接计数 DOS 下为 2.0e-9 s⁻¹（§4.2）。
9. **在 MECP 附近，闭壳层单重态有 RHF→UHF 不稳定性。** Mn(CO)₅Br 的破缺对称 UKS
   单重态比 RKS 低 330–350 cm⁻¹，⟨S²⟩ 为 0.40–0.44。流程保留闭壳层单重态，与
   SPINKS 在这个例子里的 `SurfCrossOpt` 一致，同时在日志和报告里标出这一点。
10. **极小点和 MECP 都是局部解，可能不止一个。** Mn(CO)₅Br 从单重态极小点出发时，
    三重态优化落进一个高 3.9 kcal/mol 的 C1 极小点，接着的 MECP 也落在高
    5.1 kcal/mol 的交叉缝极小上，而且两处都没有虚频，无法自动识别。流程提供三种手段：
    用 `xyz_high` 给高自旋态单独的起点，用 `mecp_guesses` 加 MECP 初猜（取最低的那个），
    以及在交叉点低于某个极小点时报警告，因为那说明这个"极小点"不是最低的。SPINKS 有
    同样的局限：它的 ORCA 优化一直保持对称，最后停在鞍点上。
11. **SPINKS 的 SOMO-CAS 漏掉了 rubredoxin(0) T/Q 交叉的主要耦合。** 中性 Fe(SCH₃)₄
    形式上是 Fe(IV)，d⁴：五重态 ROHF 的 4 个 SOMO 是 4 个 Fe 3d，第 5 个 d 轨道与硫孤对
    强烈混合（五重态 UHF 自然轨道里有一对占据 1.27 / 0.73），不在 CAS(4,4) 里。CAS(4,4)
    在我们的 ROHF 上给 15.07 cm⁻¹，在 ORCA 6.1.1 同一几何上收敛到的另一个 ROHF 解上给
    12.44；SPINKS 在模型势初猜轨道上是 202.6（§0.2 第 3 条）。把整个 d 壳层连同这对 Fe–S
    轨道放进活性空间后，结果都在 420–675 cm⁻¹：UNO CAS(6,6) 670.0（ORCA 两步作业
    669.1），在 SA-CASSCF 轨道上 673.6（梯度未收敛到 1e-6）；AVAS（Fe 3d）CAS(6,6) 在 ROHF 轨道上 423.6，在
    SA-CASSCF 轨道上 629.0（两个 SA-CASSCF 解的平均能量差 0.7 mEh）。k_LZ(300 K) 从
    3.9e5（SOMO）变为 7.3e7 s⁻¹；H_eff 在几百 cm⁻¹ 时 LZ 概率已接近饱和，所以 423.6 与
    673.6 的速率只差 7 %。Fe(III)（1−，d⁵）的 SOMO 就是整个 d 壳层，Fe(II)（2−，d⁶）的
    CAS(4,4) 只缺一个双占 d 轨道：这两种情况 SOMO-CAS 与 AVAS SA-CASSCF 只差 1 % 和
    13 %（§4.4）。过渡金属的 SOC 应当用 `soc_active='avas'` 或 `'uno'`，最好再加
    `soc_orbitals='sa-casscf'`。
12. **NAST 2.0 的磁场 LZM（`sp = .true.`）第三个交叉读错了态密度的位置。** `rate.f90`
    里，单重态 → 三重态 M' = +1 的交叉（在 E_X + gμ_B B/2）用 `dosX(i−j+1+binX3)`，即以
    binX 为原点的 ρ_X 加上 binX3 的偏移：横向态密度整体高了 binX3 − binX 个格点。B = 0
    时偏移为零，我们与 NAST 差 2.8e-15；B = 200 T 时差 9.7 %，在我们这边模拟这个偏移后差
    7.6e-15（`tests/test_isc_kinetics.py` 的 `compare_lzm`）。我们的实现
    （`kinetics.zeeman_rates`）每个交叉都以自己的阈值为原点。
13. **NAST 的 Zhu–Nakamura Stokes 相位算错了（未初始化变量）。** `math_functions.f` 的
    `cgamma` 用 `IF (X1 .LT. 0)` 判断是否走反射公式，但 X1、Y1 只在实部为负时才赋值；
    ZN 调用时参数是纯虚数 iδ/π，于是读的是未初始化的变量。在这里编出来的 NAST 里它走了
    反射分支，返回 arg Γ(−z) = −arg Γ(z)，还把未初始化的 X1、Y1（~1e-309）写回调用者的
    参数，使 δ/π 变成 0：φ_S 变成 arg Γ(iδ/π) − π/4，而不是
    −δ/π + (δ/π) ln(δ/π) − arg Γ(iδ/π) − π/4（δ → 0 时 π/4 对 −π/4）。Fortran 小程序
    （`wf_dev/zn/ftest/t.f90`）在 y = 0.13494 上复现了 atan = −1.49388 和参数被改写。
    影响 sloped 情形 b² > 0（能隙中点以上）和 peaked 情形 E > E_b；手册例子里 P 最多差
    0.062。`stokes_phase(nast_cgamma=True)` 复现它（parity），默认用正确的相位。
14. **NAST 的 ZN 另三处：** peaked 情形 γ → 1（R_t = R_b）时 NAST 用
    a² = (E₂″ − E₁″)/(4μΔE)，正确的极限是 (E₂″(R_b) − E₁″(R_t))/(4μΔE²)（`nast=True`
    保留 NAST 的）；a < 1 时 NAST 读一个表 `omega_grid_small_aa` 加修正，这个文件不在它的
    发行包里（我们不加，并给出警告）。peaked 情形找 R_t（下绝热面的顶）的黄金分割
    （`zn_param.f90` 的 `minimize_func`）有两处错：用区间两端的二阶导数决定求极小还是极大，
    而下绝热面在顶的两侧仍是透热面的正曲率，所以它求的是极小，R_t 停在区间端点
    x_c ± 10⁻⁴；求极大的分支区间更新方向也是反的。R_t 错了以后 γ > 1、a² < 0（SOC 5 cm⁻¹
    的例子 a² = −7.3×10⁷，正确值 1.42×10⁶），每个格点都是 NaN——我们三个 peaked 例子（SOC 5、
    50、200 cm⁻¹）原样都是这样。两处都改正后（`wf_dev/zn/nast_peaked_fix.py`），R_t、R_b
    与我们的一致到 2e-9 bohr，γ 到 1e-10，a² 到 4e-5（ΔR 只有 1.9e-4 bohr）；SOC 5 的例子 E < E_b 的格点与 `nast=True` 差 ≤ 2.3e-7
    （相对 6e-4），E > E_b 仍是 NaN；SOC 50 的例子 E < E_t 的格点在 `zn_prob_peaked` 里算出
    的值与我们一致（第一格 1.31688e-7），但写出的每个格点仍是 NaN，原因没有追到。NAST 的
    peaked 中间区每个格点约 14 s（800 万次 QUADPACK 调用），SOC 200 的例子 50 分钟没跑完。
15. **NAST 的 sloped（LZ 型）ZN 公式在弱耦合下不准。** 与 sloped 线性模型的精确耦合通道解
    比较（`tests/test_isc_zn.py`，§4.5）：a² ≲ 4 时 ZN 在 25 % 以内（WC 差 30 %–60 倍）；
    a² = 450 时交叉点以上和深隧穿区在 16 % 以内，但交叉点稍下方（b² 在 −15 到 −0.5 之间）
    只有精确值的 0.38–0.57；CH₂ 的 HF 交叉（a² = 1.3×10⁶）上 ZN 只有精确值的 0.013–0.67，
    而 WC（一阶微扰）与精确值差 < 2 %。所以 a² > 10 的 sloped 交叉用 k_WC（报告里注明）。
    peaked（NT 型）的公式与 MESMER 的 ZN 实现（Shchepanovska 等，arXiv 2101.10796 的 SI）
    逐项相同，弱耦合下与 WC 一致（逐点 4–12 %，k(T) 0.6 %）。
16. **Mn(CO)₅Br 单重态 CASSCF 不收敛的原因：活性空间不平衡。** AVAS（Mn 3d，阈值 0.2）
    选出的 CAS(8,6) 或 (10,7) 里双占轨道多于空轨道：两个 e_g* 空轨道转成了两个 t₂g 的
    CO π* 伙伴，剩下的活性双占轨道占据 1.9993–1.9998、Mn 3d 权重约为 0，几乎与芯轨道
    冗余，它们和芯轨道之间的转动几乎不改变能量，CASSCF 于是游走（|g| 1e-3–1e-2，
    E ±1e-4），永不收敛。另外，单重态几何上三重态 ROHF 会落到高解（−4285.8603 对
    −4285.9713 Eh），那里 AVAS 选出 CAS(8,7)，与其余点不可比。解决：平衡的 CAS(N,N)（每个
    活性双占轨道都有空轨道伙伴），各态从自己的 ROHF/RHF 出发，所有点用同一个 N
    （`refine_active='avas'`，默认 N 取两态在 MECP 上 AVAS 电子数的较大者）。Mn 上
    CAS(8,8) 四个点都收敛；活性自然占据超出 (0.002, 1.998) 时报警。CH₂ 测试里，MECP 上的
    单重态（两个自旋在这里简并）不带罚函数时偶尔 100 步不收敛、停在另一个解上（四次运行里
    一次，MECP 上两态差 172 cm⁻¹ 而不是 5407）；现在不收敛也加 S² 罚函数重做一次（之后六次
    运行都通过，但这六次里没有再出现不收敛，重做这条路径没有被实际触发）。
17. **上坡交叉（产物比反应物高）时，NAST/SPINKS 的正向计算把隧穿算到了没有产物态的能量上。**
    WC（和 ZN）在阈值以下处处非零；如果产物的最低能级（E + ZPE）高于反应物的，能量低于它的
    跃迁没有终态。NAST 手册 §3.1 要求这种情况用 `rev = .true.`（把高能态当反应物、一次算正反
    两个方向），SPINKS 没有这样做。Mn(CO)₅Br（单重态 → 三重态，产物能级比反应物高
    12211 cm⁻¹，比阈值 11896 还高 316；k_LZ(300 K) 1.87e-9 → 2.69e-10，k_WC 1.1e-9 → 0）和 CH₂（三重态 → 单重态）都是上坡。CH₂ 的 MP2 修正
    流程里，产物能级 7103 cm⁻¹ 高于阈值 6963：k_WC(300 K) 从 1.8e6 降到 1.8e-6 s⁻¹，k_ZN 从
    9.8e4 降到 1.1e-6，k_LZ 从 2.1e-5 降到 5.9e-6——十二个数量级的"隧穿"都是这种非物理跃迁。
    现在 `Crossing.floor_cm1`（流程取产物与反应物 E + ZPE 之差，refine 时用修正能量）以下的
    格点 LZ、WC、ZN 概率一律为零（`Options.floor`，默认开；`parity='nast'` 不变）；报告里写出
    产物能级以及它是否高于阈值。

---

## 1. SPINKS 实际跑了哪些 ORCA 计算

论文 Figure 1、"Materials and Methods" 和 Steps 1–12；模板来自仓库
`examples/Spin_Inversion_Mn_byp_Br_CO3_zero_singlet_triplet/step1_orca_input_templates.txt`。
表中的 ORCA 关键词都已对照 SI 和例子的输入文件逐字核对 `[V]`；例子用的是
B3LYP D3 def2-TZVP（ORCA 5.0.4）。

| SPINKS 步骤 | ORCA 作业 | 关键词 | SPINKS 从输出取什么 |
|---|---|---|---|
| 1 极小点 | 两个自旋态各做 Opt+Freq（论文 B3LYP-D3/def2-TZVP；脚本默认 PBE/def2-TZVP） | `! {method} {basis} TightSCF SlowConv Opt Freq`，`%scf MaxIter 1500 SOSCFStart 0.01 LevelShift 0.5` | 能量、频率、ZPE、转动常数；按 E+ZPE 定参考态 |
| 1 插值扫描 | 两态各做单点，在两极小点之间做 10 点笛卡尔线性插值 | `! {method} {basis} TightSCF SlowConv` | 能隙最小的点作为 MECP 初猜 |
| 1 MECP | `SurfCrossOpt`（Harvey 型） | `%mecp Mult {mult_other} end` | MECP 几何 |
| 2 轨道 | 在 MECP 上对高自旋态做 **HF 层次**的 ROHF，以及 UHF+UNO | `! ROHF {basis}`、`! UHF {basis} UNO` `[?]` | SOMO（默认活性空间）；或 UNO 占据数给出的更大活性空间 |
| 2 定域化 | SOMO 的 Pipek–Mezey 定域化和 Mulliken 布居 | — | 只用于分析（判断金属中心性） |
| 2 SOC | 论文说在 ROHF 轨道上做 CASCI；实际输入没有 `MORead`，ORCA 在模型势初猜轨道上做 CASCI（§0.2 第 3 条）；SOMF，QDPT | `! ROHF {basis}`，`%rel SOCType 3; SOCFlags 1,4,3,0; SOCMaxCenter 4`，`%casscf maxiter 1; mult 1,3; nroots 1,1; nel 2; nOrb 2; rel dosoc true end` `[V]`（SI Part S2 p. S24） | M_S 分辨的 SOC 矩阵元（实部和虚部） |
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

* **算符（已实现，`soc.somf_integrals`）。** Neese 2005 式 19：
  z = h¹ᵉ + J − 3/2 K，乘 α²/2；h¹ᵉ 用 `int1e_pnucxp`，J、K 用 `int2e_p1vxp1`
  （PySCF `direct_mapdm`，CPU，O(N⁴)），RI-J 用 `int3c2e_pvxp1` 加 `int2c2e`。
  ORCA 的 `SOCFlags a,b,c,d` 含义没有在手册网页里找到，按 ORCA 6.1.1 自己打印的
  说明逐个试出来 `[V]`：
  * a（单电子项）：1 = 开；
  * b（Coulomb）：0 关，1 格点，2 COSJ（半数值），3 RI（需要 AuxJ），4 精确积分；
  * c（交换）：0 关，1、2 为 DFT Xα = 0.7 的 Veff 型，3 = "AMFI type"：Coulomb 用精确
    积分时与 J 一起按 `SOCMaxCenter` 取多中心积分（MaxCenter 4 即全部），Coulomb 用
    RI 时只取单中心；
  * d（DFT 相关）：0 关；`SOCMaxCenter 1` 报 "AMFI is deprecated"。

  对应关系（CH₂、H₂CO、H₂CN、C₂H₄ 上逐元验证）：

  | 本实现 `method` | ORCA | 说明 |
  |---|---|---|
  | `'exact'` | `SOCFlags 1,4,3,0` + `SOCMaxCenter 4`；也是无 AuxJ 时 CASSCF+SOC 的默认 | SPINKS 用的就是它 |
  | `'ri1x'` | `RI-SOMF(1X)` 关键词（= `SOCFlags 1,3,3,0` + `def2/J`） | 便宜；SOC_eff 与 exact 差 1–4%（CH₂、H₂CO、H₂CN），C₂H₄ 的 0.5 cm⁻¹ 弱耦合上差 19% |
  | `'1e'` | `SOCFlags 1,0,0,0` | 只作检验 |

  **平均场密度是态平均的 CASCI 密度**（两个多重度各占一半），不是 SCF 密度：用 SCF
  密度时 CH₂ 的 1e+J 是 9.030 cm⁻¹，态平均密度是 9.027，ORCA 是 9.027。
* **跃迁矩阵元（已实现，`soc.soc_matrix`）。** 闭壳层核心没有贡献，只需活性空间。
  没有走 Wigner–Eckart：每个态在 M = S 扇区求出后用 S₋ 生成全部 M 分量，
  ⟨I|a†_{pσ}a_{qσ′}|J⟩ 对四个自旋块统一取 a_{pσ}|I⟩ 与 a_{qσ′}|J⟩ 的内积。这样不需要
  CG 表和相位约定，结果与 ORCA 的相位只差每对态一个整体符号。
* **输出。** 复数矩阵 ⟨S M|H_SO|S′ M′⟩，相位约定与 ORCA 对齐（SPINKS Table 3 给出了
  实部和虚部）。由它得到 SOC_eff（式 1）、SOC_int（式 2，±M 合并）和 M_S-specific
  （式 3）。
* **活性空间。** 默认用 ROHF 的 SOMO，即 CAS(n_SOMO, n_SOMO)；可选按 UNO 占据数阈值
  选。PM 定域化和 Mulliken 布居只用于报告。
* **对 SOC 精度的预期。** SPINKS 自己的结果表明 SOC 对几何和程序都非常敏感：在同一个
  rubredoxin 几何上，ORCA 给 30.88 cm⁻¹，GAMESS 给 156.81 cm⁻¹。所以验收只针对
  **同一几何、同一组设置**下的 ORCA，而不是文献数值。

### 3.3 非绝热统计动力学（纯 CPU）

NAST 手册给出的公式如下 `[V]`；实现时发现的偏差见 §0.2，本节末尾汇总：

* **有效 Hessian：** H_eff = (|g₁|H₂ ± |g₂|H₁)/(|g₁| ± |g₂|)。"+" 用于 peaked 交叉，
  "−" 用于 sloped 交叉。
* **投影：** 在质量加权空间里投掉平动、转动和反应坐标（RC）。RC 单独做投影
  P_rc H P_rc，其本征矢回到笛卡尔坐标后给出 μ⊥ = 1/(kᵀk)。
* **态密度：**
  * 振动部分手册说用 1 cm⁻¹ 网格上的直接计数，代码实际只放单模泛音（§0.2 第 1 条）；
    本实现默认用 Beyer–Swinehart 直接计数；
  * 转动部分用经典不对称陀螺，ρ_rot = 4√(2E)/ℏ³ · √(I_A I_B I_C)；
  * 两者卷积得到转振态密度。
* **跃迁概率：**
  * LZ 双通过：P = 2p − p²；
  * WC 用 Airy 函数（`scipy.special.airy`）；
  * WC 的值一旦 ≥ 1，从该点起截断为零。
* **速率：** k(E) = σN_X(E)/(hρ_R(E))，其中 N_X = ∫ρ_X(E−ε)P(ε)dε。k(T) 对 N_X 做
  Boltzmann 平均，Q_R 由 ρ_R 积分得到。
* **反应路径简并度 σ：** 由 σ_R、σ_X 和手性异构体数决定（Fernández-Ramos 2007）。

**已解决 `[V]`：**

* 有效 Hessian 用 Lagrange 形式（§0.2 第 2 条）。上面的范数形式只在 g₁、g₂ 共线时
  与之相同，且 SPINKS 把参考态放在 H₁ 槽位。
* RC = 质量加权下 P_TR⊥ M^{-1/2}(g₂−g₁) 归一化；μ = 1/Σ s_i²/m_i（SPINKS 的
  "direct" 约化质量，Mn 例子 14.1676 amu 复现到 1e-15，质量用标准原子量，不用 ORCA
  `.hess` 里四舍五入的质量）。
* |Δg| 是全梯度差的模，不投影；ḡ = √(|g₁·n||g₂·n|)，n = Δg/|Δg|（SPINKS 的
  "PROJECTED_GRADIENT_MEAN"）；`seam` 同时给出 √(|g₁||g₂|)。
* SPINKS 报告的 "λ = 0.98" 只是诊断量，不进入下游；Mn 例子里 Lagrange λ = 0.9065，
  范数权重 0.9058。
* 振动 DOS 见 §0.2 第 1 条；NAST 的其余约定见第 6 条。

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

### 4.1 进度（2026-12-03）

| ID | 状态 | 说明 |
|---|---|---|
| SI0 | 大部分由现成数据代替 | SPINKS 仓库的 11 个例子带完整 ORCA 5.0.4 输出（极小点、MECP、Engrad、SurfCrossNumFreq、SOC），直接作 SI1/SI5 的 oracle；NAST 从源码编译（gfortran + LAPACK，MKL 的 `vdtgamma` 用 Fortran `gamma` 代替，只有 Zhu–Nakamura 用到），另编一份把输出格式改成 `es24.15`/`ES30.16` 的全精度版本。SOC 和 MECP 用 ORCA 6.1.1 在小分子上自建 oracle（§6）。过渡金属上的两步 SOC oracle（ROHF → MORead CASCI）已在 Mn(CO)₅Br 和 Ni 例子的 MECP 上跑过（§4.2、§4.3） |
| SI1 | **完成** | `kinetics.py`、`seam.py`，§0.1 |
| SI2 | **完成** | `mecp.py`；过渡金属上的验证：从 ORCA 的 Mn(CO)₅Br MECP 出发 5 步收敛，离 ORCA 几何 0.0017 Å；Ni 例子 MECP 与 ORCA 的几何 RMSD 0.08 Å，能量差 0.2 mEh（与极小点上的方法差一致）。断点续算在 `workflow.py` 里。两态分卡并行（`mecp_parallel`，高自旋态在第二张卡的子进程里）：rubredoxin T/Q 的 MECP 循环 196 s → 101 s，路径和能量不变。还缺：`features.register` 的 inverse check |
| SI3 | **完成** | `soc.py`；Mn(CO)₅Br（S/T）和 Ni（D/Q）的 ORCA 两步对照已过（§4.2、§4.3）；CASCI 走 `casscf_gpu`（`soc_device`）；活性空间 SOMO / UNO（`soc_active='uno'`，ORCA 两步 UNO 作业对照 670.0 对 669.1 cm⁻¹）/ AVAS（`'avas'`）；SA-CASSCF 轨道见 SI8 |
| SI4 | **完成** | `electronic.py` 加 `workflow.py` 的两个极小点步骤；验收见 §0.1 和 §4.2（单重态频率与 ORCA 差 ≤ 1.0 cm⁻¹，ZPE 差 0.01 kcal/mol）。DFT Hessian 默认带格点响应（§0.2 第 7 条） |
| SI5 | **完成** | `workflow.crossing_analysis`：在 SPINKS 的 ORCA MECP 几何上，μ 差 0.01 %，\|Δg\| 差 0.3 %，ḡ 差 0.8 %，λ 差 0.1 %，28 个横向频率平均差 2.9 cm⁻¹、最大 10 cm⁻¹（换 5 级格点结果不变，所以不是格点问题；剩下的差应来自 RIJCOSX 对 DF，以及 ORCA 数值 Hessian 的步长误差），Hessian 矩阵元差 ≤ 0.007 |
| SI6 | **完成** | `workflow.py`、`plots.py`；Mn(CO)₅Br（S/T，闭壳层对开壳层）和 Ni（D/Q，两个开壳层，半整数自旋）端到端结果见 §4.2、§4.3；Fe/rubredoxin 六个例子见 §4.4 |
| SI7 | **完成** | profile：rubredoxin 位点上 exact SOMF 的两电子 J/K 占 SOC 步的大头；`somf_gpu.py` 把它做成一次 GPU4PySCF J/K（63 s → 16 s，与 libcint 差 1e-13），CASCI 也上 GPU |
| SI8 | **完成** | ① DLPNO-CCSD(T0) 单点修正（`refine='command'` + `refine_dlpno.py`，代码留在 `dlpno-gpu` 分支，不合并）；② NEVPT2 态能（`refine='nevpt2'`）、SA-CASSCF 轨道（`soc_orbitals='sa-casscf'`）、AVAS 活性空间；③ 4d/5d SO-ECP（卤素原子 ²P 分裂的物理检验）；④ KIE（`Workflow.isotopologue`，WC 含 Airy 隧穿）和磁场（Zeeman LZ，NAST 2.0）。⑤ 各点统一的 CAS(N,N) 活性空间（`active.py`，单重态 CASSCF 不收敛的原因见 §0.2 第 16 条）；⑥ 高水平 MECP（`refine_mecp`，平移的 DFT 面）；⑦ Zhu–Nakamura（`zhu_nakamura.py`，MECP 的线性模型，与 NAST 逐格点一致；NAST 的三个问题见 §0.2 第 13–15 条）；上坡交叉的产物能级下限（§0.2 第 17 条）。结果见 §4.5 |

### 4.2 Mn(CO)₅Br 端到端（B3LYP-D3BJ/def2-TZVP，DF，3 级格点，一张 A100）

数据在 `$PSCRATCH/spin_crossing/wf_dev/mnco5br/`。`run2/` 从 SPINKS 的单重态极小点出发，
两个态用同一个起点。`run3/` 给三重态单独的起点（`xyz_high`），用的是 SPINKS 的三重态
几何。SPINKS 列是它仓库里的 ORCA 5.0.4 + NAST 输出（RIJCOSX）。

| 量 | run2（默认起点） | run3（三重态从 SPINKS 几何出发） | SPINKS |
|---|---|---|---|
| 单重态极小点 E / Eh；ZPE / cm⁻¹ | −4291.759155；9591.7 | 同 run2（断点复用） | −4291.759596；9587.3 |
| 三重态极小点 E / Eh；最低频率 | −4291.691860；37.4（C1） | −4291.698134；1.0（C1，先 8 步收敛到 −144.9 cm⁻¹ 鞍点，再沿虚频模式走开） | −4291.692887；**−145.8**（鞍点） |
| MECP E / Eh；步数 | −4291.689876；44 | −4291.697974；30 | ORCA −4291.69196（RKS）；**横向虚频 −83.7** |
| MECP 类型；μ / amu；ZPE_X / cm⁻¹ | sloped，横向无虚频；13.10；8493 | peaked，横向无虚频；12.65；8059 | sloped；13.69；7823 |
| SOC_eff（exact SOMF，ROHF 轨道）/ cm⁻¹ | 242.1 | 256.9 | 167.1（模型势初猜轨道，§0.2 第 3 条） |
| 阈值（ZPE 校正，参考态单重态）/ cm⁻¹ | 14107 | **11894** | 13100 |
| k_LZ(300 K) / s⁻¹：直接计数 DOS；NAST 约定 | 3.4e-16；2.9e-17 | **2.0e-9；2.2e-12** | 2.8e-15 |
| GPU 墙钟 | 537 s（单重态 44 s，三重态 123 s，扫描 33 s，MECP 263 s，Hessian 15 s，SOC 54 s） | 494 s（单重态复用） | ORCA 12 核约 4.7 h，其中 `SurfCrossNumFreq` 88 + 79 min |

* 表中 run2、run3 的 Hessian 是旧做法（不带格点响应，加平移求和规则修正）。**`run4_gr/`
  用 run3 的输入、默认的格点响应 Hessian 从头重跑**（492 s）：单重态极小点几何不变，频率
  与 run3 最大差 0.53 cm⁻¹，ZPE 9592.6（与 ORCA 最大差 1.01、平均 0.47 cm⁻¹）；三重态沿
  虚频走开后落到与 run3 等价的极小点（CO 置换，原子间距谱差 0.05 Å，E 差 9e-6 Eh），
  ZPE 8413.4；MECP 同样 30 步，E 差 7e-7 Eh；μ 12.648 amu，ZPE_X 8060.5（run3 8058.5）；
  SOC_eff 256.87；阈值 11895.7 cm⁻¹（+1.3）；k_LZ(300 K) 1.87e-9 s⁻¹（直接计数，run3
  1.96e-9），NAST 约定 2.20e-12（run3 2.23e-12）。所有 Hessian 的求和规则误差 ≤ 1e-8。
* run2 是 §0.2 第 10 条的例子：两个解都是局部极小，流程本身无法分辨。run3 的交叉缝极小比
  run2 低 5.1 kcal/mol，也比 ORCA 那个交叉缝鞍点（在我们的方法下重新收敛：
  −4291.691579，C2v，横向虚频 −106）低 4.0 kcal/mol。
* 从 ORCA 的 MECP 几何出发，我们的 MECP 优化 5 步收敛，离 ORCA 的几何 0.0017 Å。
  从 SPINKS 的三重态几何出发，26 步收敛，落在同一个交叉缝鞍点（Cs，−111.9）。从这个鞍点
  沿虚频模式向两侧各走 0.1 bohr，都在 68 步内收敛到 run3 的交叉缝极小（能量差 2e-6 Eh）。
* MECP 初始 Hessian：用两个极小点的解析 Hessian 作初猜（`mecp_hess0='minima'`）在
  Mn 上反而更慢（44 步，单位阵 0.5 是 35 步）。在 CH₂ 上两者一样，所以默认改回单位阵。
* **两步 SOC oracle（ORCA 6.1.1，run2 的 MECP）。** ORCA 的 NoRI ROHF 三重态是
  −4286.016885859 Eh；我们不用 DF 的 ROHF 是 −4286.016885864，同一个解（流程默认用 DF，
  ROHF 能量高 0.55 mEh，SOC_eff 只差 0.009 cm⁻¹）。CASCI 两个态的能量一致到 1e-8。
  RI-SOMF(1X)：⟨S,0|H_SO|T,0⟩ ORCA 241.505i，我们 241.5048i；±1 分量 0.015 ∓ 0.021i，
  两边相同（只差一个整体符号）。exact SOMF：ORCA 242.084i，我们 242.0839i。ORCA 单核
  串行跑了 20 min；我们在 CPU（libcint，32 线程）上用了 75 s。

### 4.3 Ni 例子（[Ni(CH₃)(OH)(CO)]⁺，二重态/四重态，同一方法，两个态都是 UKS）

`$PSCRATCH/spin_crossing/wf_dev/ni_oac/run1/`。两个极小点各从 SPINKS 的几何出发，整条链
在 GPU 上跑了 328 s。

| 量 | 我们 | SPINKS |
|---|---|---|
| 二重态极小点 E / Eh；⟨S²⟩；ZPE / cm⁻¹ | −1737.034094；0.8205；12440.1 | −1737.034465；0.8195；12442.8 |
| 四重态极小点 E / Eh；ZPE / cm⁻¹ | −1737.003692；11633.7 | −1737.003892；11630.6 |
| 极小点频率与 ORCA 之差 | 最大 2.9 / 3.5 cm⁻¹，平均 1.1 / 0.6 | — |
| MECP E / Eh；二重态 ⟨S²⟩；步数 | −1737.002965；1.658；47 步 | −1737.003164；1.661；几何 RMSD 0.081 Å |
| μ / amu；\|Δg\|；ḡ | 1.524；0.02460；0.01110 | 1.647；0.02690；0.01113 |
| 20 个横向频率；ZPE_X / cm⁻¹ | 与 SPINKS 最大差 76、平均 23 cm⁻¹（几何不同）；11217 | 11372 |
| 阈值 / cm⁻¹ | 5609 | 5799 |
| SOC_eff / cm⁻¹ | **7.14**（CAS(3,3)，ROHF SOMO） | **340.0**（模型势初猜轨道） |

* 表中是旧做法（不带格点响应，加求和规则修正）的 `run1/`。**`run2_gr/` 用格点响应
  Hessian 从头重跑**（332 s）：极小点几何不变（四重态差 0.0004 Å）；二重态频率与 run1 最大差
  2.9 cm⁻¹，ZPE 12435.1（run1 12440.1）；四重态最大差 1.5 cm⁻¹，ZPE 11635.9（11633.7）；
  与 ORCA 相比，二重态最大差 4.3、平均 1.5 cm⁻¹（run1 2.9 / 1.1），四重态 2.5 / 0.55
  （run1 3.5 / 0.62）；ZPE_X 11217.7，阈值 5614.6 cm⁻¹（run1 5609.0），k_LZ(300 K)
  0.120 s⁻¹（run1 0.127）。哪个对，用格点响应梯度的有限差分 Hessian 判断
  （`small_rho_cutoff=0`，`conv_tol_grad=1e-9`，五点公式、步长 2e-3 bohr，
  `wf_dev/gridresp/check_ni_fd4.py`）：二重态上格点响应 Hessian 差 1.3e-4（频率
  0.42 cm⁻¹，ZPE 差 0.5 cm⁻¹），求和规则修正差 7.0e-4（2.9 cm⁻¹，ZPE 差 5.6 cm⁻¹）；
  四重态上 3.1e-5（0.15 cm⁻¹，ZPE 差 0.3）对 2.6e-4（1.5 cm⁻¹，ZPE 差 2.4）。所以
  格点响应版本更准；与 ORCA 的差是两边的方法差（RIJCOSX 对 DF、格点不同），不是我们
  Hessian 的误差。
* **SOC 差 48 倍，原因是 §0.2 第 3 条。** ORCA 两步作业（ROHF → MORead CASSCF maxiter 1）
  在我们的 MECP 上给出 ⟨D,½|H_SO|Q,½⟩ = −5.008i，±分量 −0.281 − 0.488i 和
  −0.162 + 0.282i。我们的结果是 +5.0078i、+0.2800 + 0.4885i、+0.1617 − 0.2820i，只差一个
  整体符号（RI-SOMF(1X) 同样一致：4.984 对 4.98）。所以，按 SPINKS 论文写的做法，即在
  高自旋 ROHF 的 SOMO 上做 CAS(3,3)，SOC_eff 就是 7 cm⁻¹。340 cm⁻¹ 来自没有做 SCF 的
  初猜轨道。物理上，CAS(3,3) 里能量最低的二重态主要是三个 SOMO 自旋耦合出的二重态，与
  四重态之间的一阶 SOC 本来就小；而 UKS 二重态在 MECP 处 ⟨S²⟩ = 1.66，说明 CAS(3,3) 未必
  描述得了那个二重态。这正是 SI8 第 ② 项（更大的 CAS、SA-CASSCF 轨道）要处理的问题，
  结果见 §4.5：SA-CASSCF 轨道上 CAS(3,3) 给 11.7 cm⁻¹（UHF 自然轨道的活性占据都是
  1.00，与 SOMO 是同一个空间），AVAS（Ni 3d）CAS(7,5) 给 134–194 cm⁻¹（这个 SA-CASSCF
  200 步内不收敛，两次运行停在不同的点上）。

### 4.4 Fe/rubredoxin 位点（Fe(SCH₃)₄，SPINKS 的六个例子，PBE/def2-TZVP，DF，无色散，3 级格点）

`$PSCRATCH/spin_crossing/wf_dev/rubredoxin/`（输入由 `mk_inputs.py` 生成，SPINKS 的数据只
在 `$PSCRATCH` 里读）。每个例子的两个极小点各从 SPINKS 的 ORCA 极小点出发；整条链（两个
极小点、扫描、MECP、三个格点响应 Hessian、SOC、动力学）在一张 A100 上 6–13 min（0 T/Q
510 s，0 S/Q 360 s，−1 Q/六重态 781 s，−2 S/Q 658 s，−2 T/Q 659 s）；MECP 两态分卡并行时
0 T/Q 的 MECP 循环 242 s → 147 s。SPINKS 一行是它仓库里的 ORCA 5.0.4 + NAST 输出
（RI-J）。E_b 是 MECP 相对参考态极小点的电子能垒，阈值含 ZPE，都以 cm⁻¹ 计；H_eff 是
有效 SOC（cm⁻¹，我们这边默认 SOMO CAS、ROHF 轨道，与 SPINKS 的做法相同）；速率 300 K、
s⁻¹，直接计数 DOS（括号里是 NAST 约定，§0.2 第 1、6 条）。

| 例子（Fe 形式价态） | | E_b | 阈值 | \|Δg\| | ḡ | μ / amu | H_eff | k_LZ | k_WC |
|---|---|---|---|---|---|---|---|---|---|
| 0，T/Q（Fe(IV)，d⁴），参考态三重态 | SPINKS | 2724.1 | 2485.9 | 0.03429 | 0.01435 | 3.677 | 202.6 | 2.14e7 | 5.35e7 |
| | 我们 | 2750.6 | 2420.4 | 0.03440 | 0.01477 | 3.638 | 15.07 | 3.88e5（3.21e5） | 5.70e5（4.72e5） |
| 0，S/Q，参考态单重态 | SPINKS | 1390.8 | 1179.4 | 0.04676 | 0.02170 | 5.914 | 0（ΔS = 2） | 0 | 0 |
| | 我们 | 1592.1 | 1247.5 | 0.04718 | 0.02342 | 6.007 | 0 | 0 | 0 |
| −1，D/六重态（Fe(III)，d⁵），参考态六重态 | SPINKS | 2519.1 | 2364.5 | 0.05994 | 0.02953 | 7.512 | 0（ΔS = 2） | 0 | 0 |
| | 我们 | 2534.1 | 2361.8 | 0.05961 | 0.02932 | 7.465 | 0 | 0 | 0 |
| −1，Q/六重态，参考态四重态 | SPINKS | 1876.0 | 1655.1 | 0.03411 | 0.01670 | 7.028 | 268.5 | 1.80e9 | 4.18e9 |
| | 我们 | 1890.6 | 1539.2 | 0.03429 | 0.01670 | 6.804 | 812.7 | 3.16e10（4.80e9） | 1.66e11（2.52e10） |
| −2，S/Q（Fe(II)，d⁶），参考态五重态 | SPINKS | 6874.5 | 6796.4 | 0.05831 | 0.02295 | 4.565 | 0（ΔS = 2） | 0 | 0 |
| | 我们 | **10320.9** | **10078.2** | 0.07494 | 0.03258 | 4.960 | 0 | 0 | 0 |
| −2，T/Q，参考态五重态 | SPINKS | 3750.2 | 3666.1 | 0.03866 | 0.01503 | 3.967 | 113.6 | 1.68e4 | 2.85e4 |
| | 我们 | 3757.2 | 3543.2 | 0.03843 | 0.01531 | 3.921 | 396.6 | 6.74e3（1.55e5） | 1.69e4（3.89e5） |

* **交叉缝几何与 SPINKS 一致的四个例子**（0 T/Q、−1 D/六重态、−1 Q/六重态、−2 T/Q）：
  E_b 差 7–27 cm⁻¹，\|Δg\|、ḡ 差 ≤ 3 %，μ 差 ≤ 3 %。阈值差 2–116 cm⁻¹，来自 ZPE：
  SPINKS 的横向 Hessian 在参考态为高自旋时权重放反（§0.2 第 2 条），−1 Q/六重态和
  −2 T/Q 差得最多。0 S/Q 我们的 MECP 高 200 cm⁻¹，因为 SPINKS 那个点有 −576 cm⁻¹ 的横向
  虚频（§0.2 第 5 条），我们收敛到的点横向无虚频。−2 S/Q 我们的交叉缝极小比 SPINKS 的高
  3450 cm⁻¹，是另一个局部解（§0.2 第 10 条）；ΔS = 2，速率为零，没有继续追。
* **速率差主要来自 SOC。** 三个 ΔS = 1 的例子，H_eff 与 SPINKS 差 3–13 倍，原因是
  SPINKS 的 SOC 在模型势初猜轨道上（§0.2 第 3 条）；ΔS = 2 的三个例子 SOC 精确为零
  （SOMF 是单电子算符，`soc` 不算积分直接返回零矩阵），SPINKS 同样输出零。0 S/Q 的报告
  里以前有 5.2e-5 cm⁻¹，是在 ΔS = 2 直接置零之前算的；用存下的几何重算 SOC 步
  （`zero_sq_redo/`）后为 0。
* **活性空间（SI8 ②）。** 同一 MECP 上换活性空间和轨道（`soc_variant.py` 只重算 SOC 和
  动力学）：

| 例子 | SOMO CAS，ROHF | AVAS（Fe 3d），ROHF | AVAS，SA-CASSCF | UNO，ROHF / SA-CASSCF | ORCA 两步 | SPINKS |
|---|---|---|---|---|---|---|
| 0 T/Q：H_eff；k_LZ | CAS(4,4) 15.07；3.88e5 | CAS(6,6) 423.6；6.86e7 | 629.0；7.34e7 | CAS(6,6) 670.0 / 673.6；7.37e7 / 7.37e7 | SOMO 12.44（另一个 ROHF 解），UNO 669.1 | 202.6 |
| −1 Q/六重态 | CAS(5,5) 812.7；3.16e10 | — | CAS(5,5) 805.8；3.16e10 | — | — | 268.5 |
| −2 T/Q | CAS(4,4) 396.6；6.74e3 | — | CAS(6,5) 349.7；6.33e3 | — | — | 113.6 |

  0 T/Q 的解释见 §0.2 第 11 条。SA-CASSCF 一步 GPU 上 35–110 s（rubredoxin 位点，389 AO）。

### 4.5 SI8 结果

**① / ② 单点修正（Mn(CO)₅Br，`run4_gr` 的几何、频率和 SOC，`refine_run.py`）。** 四个
单点：两个极小点各自的态，MECP 上两个态。E_X 取 MECP 上两态的平均，ZPE 仍用 DFT 的。

| 方法 | 绝热能隙（三重态 − 单重态）/ cm⁻¹ | DFT MECP 上两态之差 / cm⁻¹ | 电子能垒 / kcal/mol | k_LZ(300 K) / s⁻¹ | GPU 墙钟 |
|---|---|---|---|---|---|
| B3LYP-D3BJ/def2-TZVP（DFT） | 13390.5 | 0 | 38.39 | 1.87e-9 | — |
| SC-NEVPT2，SOMO CAS(2,2)（每个态带 S² 罚函数的旧做法） | 27273.7 | −3399.2 | 82.81 | 8.2e-42 | 161 s |
| SC-NEVPT2，AVAS（Mn 3d）CAS(8,6)，200 步 | 14000.0 | −9085.5 | 48.29 | 1.2e-16 | 671 s（CASSCF 四点都未收敛） |
| DLPNO-CCSD(T0)，TightPNO | 15162.2 | −776.1 | 44.46 | 7.1e-14 | 2310 s（单重态每点约 4 min，三重态约 15 min） |

表中的 k_LZ 是加产物能级下限（§0.2 第 17 条）之前的。加了以后：DFT 的产物能级（12211 cm⁻¹）
比阈值（11896）高 316 cm⁻¹，k_LZ(300 K) 1.87e-9 → 2.69e-10；DLPNO 的产物能级 13983 在阈值
14018 以下，k_LZ 不变。

* **DLPNO-CCSD(T0)**（`refine_dlpno.py`，TightPNO，ROHF 参考，冻芯，`DLPNO_OFFLOAD=1`）把
  绝热能隙从 13391 提到 15162 cm⁻¹，能垒从 38.4 提到 44.5 kcal/mol，k_LZ(300 K) 从 1.9e-9
  降到 7.1e-14 s⁻¹。DFT MECP 上两态差 776 cm⁻¹（三重态低），所以 E_X 取平均的误差在
  ~1 kcal/mol 量级；三重态在 MECP 上与在自己的极小点上几乎同能（差 8e-7 Eh），说明这个
  水平下交叉点离三重态极小点更近。
* **NEVPT2 两行都不可靠，只作流程演示。** SOMO CAS(2,2)（旧做法）在单重态极小点上 CASSCF
  50 步不收敛（其余三点收敛）。AVAS（Mn 3d，阈值 0.2）选出 CAS(8,6)，四个点在 200 步、收敛阈值
  1e-8 下都不收敛，单重态极小点的 NEVPT2 能量随设置变 27 mEh（50 步 −4289.0783，200 步
  −4289.0506 / −4289.0517）。原来每个态都加 S² 罚函数（`fix_spin_`），它让 CASSCF 振荡：
  同一个三重态、同一组 AVAS 轨道，带罚函数 100 步不收敛、能量时升时降，不带罚函数 75 步
  收敛；不带罚函数但 CI 收敛阈值用流程原来的 1e-12，同样 100 步不收敛
  （`wf_dev/mnco5br/casscf_conv.py`）。流程现在先不带罚函数，落到别的自旋上才加（MECP 上
  的单重态就是这样：不带罚函数时落到三重态），CI 用求解器默认的收敛阈值。这样三重态极小
  点收敛了，其余三点仍不收敛；而且单重态极小点上三重态 ROHF 经内部不稳定重启落到另一个
  解，AVAS 选出 CAS(8,7)，与其余点的 CAS(8,6) 不可比（`run5_nevpt2_avas4/`，绝热能隙
  7774 cm⁻¹ 没有意义）。这两个问题后来都解决了（⑤）：不收敛的原因是活性空间不平衡
  （§0.2 第 16 条），现在各点、两个态用同一个平衡的 CAS(N,N)。流程在日志和报告里对未收敛的
  CASSCF 给警告。
* **DFT 几何上的单点修正有它的限度。** NEVPT2 下 DFT MECP 上两态差 3400–9100 cm⁻¹：DFT 的
  交叉缝在这个水平下根本不是交叉，E_X 取两态平均没有意义（MECP 上 |能隙| > 1000 cm⁻¹
  时流程警告）。所以后来加了在高水平下重新找 MECP 的步骤（⑥）。

* NEVPT2 的实现与 ORCA 6.1.1 的 SC-NEVPT2（NoRI，不冻芯）在 CH₂/def2-SVP 上差 3e-9 Eh
  （三重态）和 1.4e-6 Eh（单重态）；GPU 上用精确积分的 CASSCF 时，`nevpt2_gpu` 以前误用
  了 DF 的分支（差 1e-4 Eh），已改为只在 CASSCF 本身是 DF 时走 DF。CH₂ 流程测试里，
  NEVPT2 把 HF 的绝热能隙 −10815 cm⁻¹ 改为 −5939，阈值 14715 → 11193 cm⁻¹。
* DLPNO 代码留在 `dlpno-gpu` 分支（不合并），`refine_dlpno.py` 在那个 checkout 的独立进程里
  跑；默认 (T0)，iterative (T1) 在这个分子上要的显存超过 80 GB。PNO 积分放不进显存时，
  命令里加 `DLPNO_OFFLOAD=1`（Mn(CO)₅Br/def2-TZVP 的 Qma + Qab 已 21 GB）。

**② SA-CASSCF 轨道与 AVAS（SOC）。** `soc_orbitals='sa-casscf'`：两个自旋各一个态、等权
的 SA-CASSCF（每个自旋自己的 `fix_spin_` 求解器），CASCI 在这组轨道上重现 SA 的两个态。
与 ORCA 6.1.1 收敛的 SA-CASSCF 比，CH₂ 平均能量差 3.1e-10 Eh、矩阵元差 ≤ 3.5e-4 cm⁻¹，
H₂CN 7.6e-10 Eh、≤ 4.1e-4（CPU 和 GPU 都是）。过渡金属上：

| 例子 | SOMO CAS，ROHF | SOMO CAS，SA-CASSCF | AVAS（金属 d），SA-CASSCF | SPINKS |
|---|---|---|---|---|
| Ni D/Q（§4.3）：H_eff；k_LZ(300 K) | CAS(3,3) 7.14；0.120 | 11.72；0.322 | CAS(7,5) 133.9–193.5；32–53（SA-CASSCF 未收敛） | 340.0 |
| rubredoxin 0 T/Q | CAS(4,4) 15.07；3.88e5 | — | CAS(6,6) 629.0；7.34e7 | 202.6 |

Ni 的 UHF 自然轨道活性占据都是 1.00，UNO 与 SOMO 是同一个空间（SA-CASSCF 后 11.72）。
两例里，把整个 d 壳层放进活性空间都把 SOC 提高一到两个数量级。SA-CASSCF 不一定收敛：
Ni 的 AVAS CAS(7,5) 和 rubredoxin 的 UNO CAS(6,6) 在 200 步内都没有收敛到梯度 1e-6
（后者两次运行的能量一致到 1e-6、SOC 都是 673.56；前者两次停在不同的点，134 和 194），
报告里会注明 NOT converged。CI 的收敛阈值从 1e-12 放回求解器默认值，ORCA 对照不变。

**③ SO-ECP（4d/5d）。** ECP 原子上，SOMF 的单电子 Breit–Pauli 项换成 ECP 的自旋-轨道部分
（`-ECPso`，PySCF 的 `ecpds*mdfso`、`crenbl` 等），双电子平均场仍是价电子密度的；只有标量
ECP 的原子在 SCF 之前就拒绝。物理检验（`tests/test_isc_soc.py`）：卤素原子 p⁵ 的
²P₃/₂–²P₁/₂ 分裂，三个 ²P 分量的 SA-CASSCF(5,3) 上对角化 SOMF 矩阵：Br 全电子
Breit–Pauli 3396.6 cm⁻¹，Br CRENBL SO-ECP 3936.1，I CRENBL SO-ECP 7872.1；实验 3685 和
7603。四重简并的 J = 3/2 在下，符号正确。

**④ 同位素效应和磁场（`run4_gr`，参考态单重态，阈值 11895.7 cm⁻¹）。**

* `Workflow.isotopologue(masses)` 不做电子结构：用存下的极小点和 MECP Hessian 换质量，
  重算频率、转动惯量、交叉缝的 μ 和横向频率、点群和对称数，再算速率。自身质量：
  KIE − 1 = 4e-16。C5（一个 CO 的碳）换 ¹³C：ZPE_R −44.7、ZPE_X −35.2 cm⁻¹，阈值
  +9.59 cm⁻¹，μ 12.648 → 13.081 amu，点群不变（Cs / C1）；KIE_LZ 1.0371（300 K）→
  1.0306（350 K），KIE_WC 1.0531 → 1.0475（WC 含 Airy 隧穿）。CH₂ 测试里 CD₂ 的频率满足
  Teller–Redlich 乘积规则（1e-8）。以上是加产物能级下限之前的数。加了以后，这个上坡交叉的
  有效门槛是三重态的最低能级（比阈值高 316 cm⁻¹），¹³C 对它的移动比对 MECP 小：KIE_LZ
  1.0088（300 K）→ 1.0057（350 K），KIE_ZN 1.0119 → 1.0085；k_WC 在产物能级以上已被截断
  （P_WC 先到 1），所以为零，KIE_WC 记为 nan。
* 磁场（`field_tesla`，Zeeman 分裂的交叉，`kinetics.zeeman_rates`）：双通过（默认），
  k_LZ(300 K) 0 T 1.865788e-9，1 T 1.865676e-9，10 T 1.927119e-9，100 T 2.230896e-9 s⁻¹；
  B = 0 等于有效耦合的 LZ（7.8e-15）。单通过（`field_passage='single'`，NAST 2.0 的 LZM）
  在 `run3/` 上与 NAST 比（NAST 带第 12 条的偏移）：10 T 1.5578e-12 对 1.5727e-12，100 T
  1.7319e-12 对 1.8759e-12，1000 T 8.662e-12 对 9.007e-12；模拟那个偏移后与 NAST 差
  7.6e-15（200 T，`tests/test_isc_kinetics.py`）。

**⑤ 各点统一的活性空间（Mn(CO)₅Br，`run4_gr` 的几何，NEVPT2 单点）。** `refine_active='avas'`
（`active.py`）：AVAS（Mn 3d）按数目选 N/2 个双占轨道和 N/2 个空轨道，开壳层的 SOMO 总在
活性空间里，所以每个点、两个态都是同一个 CAS(N,N)；各态从自己的 ROHF/RHF 出发，CASSCF
默认 100 步、能量收敛 1e-10。N 默认取两个态在 MECP 上 AVAS（阈值 0.2）电子数的较大者，这里
是 8。不收敛的原因见 §0.2 第 16 条。

| 活性空间 | CASSCF | 绝热能隙 / cm⁻¹ | DFT MECP 上两态之差 / cm⁻¹ | 电子能垒 / kcal/mol | 阈值 / cm⁻¹ | k_LZ(300 K) / s⁻¹ |
|---|---|---|---|---|---|---|
| AVAS 阈值 0.2，CAS(8,6) / (8,7)（旧） | 三到四个点不收敛 | 14000.0 | −9085.5 | 48.29 | — | 1.2e-16 |
| 平衡的 CAS(8,8)（`run6_avas/`） | 四点都收敛 | 14670.2 | −5556.7 | 49.66 | 15834.9 | 1.17e-17 |
| 平衡的 CAS(10,10)（`run6_avas1010/`） | 两点不收敛 | 19645.0 | −11065.1 | — | 23543 | 1.0e-33 |

CAS(8,8) 在⑥的各个点上活性自然占据为 1.93–1.97（双占）、1.00（三重态的两个单占）和
0.04–0.10（空轨道），截断处的 AVAS 权重差（`margin`）0.003–0.05。CAS(10,10) 有两个点不收敛，
能隙也离 DFT 和 DLPNO 更远，不用。用 CAS(8,8) 时，DFT MECP 上两态仍差 −5557 cm⁻¹：DFT 的
MECP 不是这个水平的交叉点（⑥）。

**⑥ 在高水平下重新找 MECP（`refine_mecp=True`，`mecp_refined` 步）。** 高水平只算能量，
不要梯度：在 DFT MECP 上算两个态的高水平能量，取 δ_s = E_s^HL − E_s^DFT，在平移的面
Ẽ_s = E_s^DFT + δ_s 上用同一个 MECP 搜索（DFT 梯度、DFT Hessian）找交叉点；在新点上再算
高水平能量、更新 δ_s，直到高水平的两态之差小于 `refine_mecp_tol_cm1`（默认 50 cm⁻¹）。
每一轮只多两个高水平单点。之后交叉点分析（DFT 的 g、H，这正是平移面的 g、H）、SOC、
动力学都在这个点上做，E_X 取高水平两态的平均。没收敛时警告并继续用最后一个点。

* **CH₂ 上验证（`tests/test_isc_workflow.py` 第 9 项，HF → MP2，命令协议）。** 4 个点：
  MP2 两态之差 3873 → −285 → 15 → −0.9 cm⁻¹。把结果和真正的 MP2 MECP（PySCF MP2 解析
  梯度 + 同一个 MECP 搜索，5 步）比：E_X 只高 16.9 cm⁻¹，原子位置最大差 0.015 bohr（离 HF
  MECP 0.169 bohr）；r(CH)/∠HCH：HF MECP 1.1548 Å / 75.14°，平移面 1.1240 / 88.66°，真正的
  MP2 MECP 1.1321 / 88.96°。如果只在 HF MECP 上算 MP2 单点，E_X 会高 5038 cm⁻¹
  （14.4 kcal/mol）。
* **Mn(CO)₅Br，SC-NEVPT2 CAS(8,8)（`run7_nevpt2_mecp/`，一张 A100，845 s 含交叉点 Hessian）。**
  3 个点：NEVPT2 两态之差 −5557 → 329 → −27 cm⁻¹，新点离 DFT MECP 1.07 bohr（最大原子位移），
  E_X 比在 DFT MECP 上取平均低 2254 cm⁻¹。新点上 SOC 310.1 cm⁻¹（DFT MECP 上 256.9），
  peaked，线性模型 a² 1.78。

| 交叉点 | 阈值 / cm⁻¹（kcal/mol） | 产物能级 / cm⁻¹ | SOC / cm⁻¹ | k_LZ(300 K) | k_WC(300 K) | k_ZN(300 K) |
|---|---|---|---|---|---|---|
| DFT（B3LYP-D3BJ），DFT MECP（`run4_gr/`） | 11895.7（34.01） | 12211.3 | 256.9 | 2.69e-10 | 0 | 2.70e-10 |
| NEVPT2 单点，DFT MECP（`run6_avas/`） | 15834.9（45.27） | 13491.0 | 256.9 | 1.17e-17 | 6.93e-18 | 1.78e-17 |
| NEVPT2，NEVPT2 MECP（`run7_nevpt2_mecp/`） | 13521.4（38.66） | 13491.0 | 310.1 | 5.59e-15 | 1.93e-15 | 5.57e-15 |
| DLPNO-CCSD(T0) 单点，DFT MECP（`run5_dlpno/`） | 14018.0（40.08） | 13983.0 | 256.9 | 7.10e-14 | 1.78e-14 | 7.77e-14 |
| DLPNO-CCSD(T0)，DLPNO MECP（`run7_dlpno_mecp/`） | 13649.8（39.03） | 13988.3 | 265.0 | 5.49e-14 | 0 | 3.98e-14 |

（都是 s⁻¹，参考态单重态，加了产物能级下限。）在 NEVPT2 下重新找 MECP 把阈值降了
2314 cm⁻¹（6.6 kcal/mol）、速率升了 480 倍：DFT MECP 上 NEVPT2 的两个态相差 5557 cm⁻¹，
取平均的 E_X 偏高很多。新的 MECP 离三重态极小点很近（三重态能量只高 430 cm⁻¹），阈值只比
产物能级高 30 cm⁻¹。

DLPNO-CCSD(T0)（`run7_dlpno_mecp/`，TightPNO，一张 A100，共 4588 s：MECP 三个点 3437 s，每个点
两个 DLPNO 单点约 18 min；极小点上两个单点 1092 s）：DFT MECP 上两态只差 −666 cm⁻¹，三个点后
−666 → −95 → 17 cm⁻¹，新点离 DFT MECP 只有 0.108 bohr；阈值降 368 cm⁻¹（1.05 kcal/mol），
SOC 265.0 cm⁻¹，peaked，a² 1.84。但产物能级（13988 cm⁻¹）比新阈值高 338 cm⁻¹，速率由产物
能级决定，所以 k_LZ(300 K) 反而从 7.10e-14 降到 5.49e-14（两次 DLPNO 运行的极小点能量差
5 cm⁻¹，来自 PNO 的差异）；k_WC 被截断为零（报告里注明）。在各自的 MECP 上，NEVPT2 和 DLPNO
的阈值只差 128 cm⁻¹（13521 对 13650），而在 DFT MECP 上取平均时差 1817 cm⁻¹（15835 对 14018）；
两个方法的绝热能隙仍差 497 cm⁻¹（14670 对 15168），速率差 10 倍。

**⑦ Zhu–Nakamura（`zhu_nakamura.py`）。** 流程从 MECP 的 |Δg|、ḡ 建一维线性模型（两个
透热态 f_a·x、f_b·x 加常数耦合 H_SO，即 NAST 的 LZ/WC 公式背后的模型），按 sloped（g₁·g₂ > 0）
或 peaked 用 ZN 公式算每个格点的概率，所以每次运行都有 k_ZN，不需要沿反应坐标的扫描（NAST
的做法是给两个态的四次多项式）。与 NAST 的逐格点对照、NAST 的问题见 §0.1 和 §0.2 第 13–15 条。
准确度：sloped 线性模型有精确解（`coupled_channel_sloped`，重整化 Numerov 耦合通道方程，
从禁区一侧积分到开放一侧，与绝热 WKB 波匹配，P = |S₁₂|²）。|Δg| 0.02、ḡ 0.01 Eh/bohr、
μ 20 amu 下，P 对精确值之比（E − E_X / cm⁻¹）：

| SOC / cm⁻¹（a²） | 公式 | −500 | −200 | −50 | 0 | +50 | +300 | +1000 |
|---|---|---|---|---|---|---|---|---|
| 20（453） | ZN | 0.950 | 0.434 | 0.461 | 0.902 | 0.938 | 0.841 | 0.977 |
| | WC | 1.017 | 1.013 | 1.014 | 1.014 | 1.015 | 1.032 | 1.019 |
| 100（3.62） | ZN | 1.023 | 0.863 | 0.860 | 0.867 | 0.970 | 0.904 | 0.985 |
| | WC | 1.303 | 1.356 | 1.403 | 1.426 | 1.454 | 2.379 | 1.633 |
| 300（0.134） | ZN | 0.869 | 0.895 | 0.956 | 0.961 | 1.016 | 1.018 | 0.753 |
| | WC | 11.8 | 18.1 | 27.2 | 33.5 | 44.3 | 14.1 | 26.7 |

强耦合（a² ≲ 4）下 ZN 在 25 % 以内，WC 差 30 % 到 60 倍；弱耦合下 WC（一阶）准，ZN 在交叉点
稍下方只有精确值的 0.38–0.57，CH₂ 的 HF 交叉（a² 1.3×10⁶）上只有 0.013–0.67。所以报告按
a² 给建议：sloped 且 a² > 10 用 k_WC，a² < 1（强耦合）用 k_ZN，其余（包括 peaked）用 k_ZN；
peaked 的公式在弱耦合下与 WC 一致（逐点 4–12 %，k(T) 0.6 %）。NAST 的 peaked ZN 在我们的三个测试
（SOC 5、50、200 cm⁻¹）上原样每个格点都是 NaN（找 R_t 的极值搜索有错，§0.2 第 14 条）；把它
改正后，SOC 5 的例子 E < E_b 的格点与 `nast=True` 差 ≤ 2.3e-7，E > E_b 仍是 NaN。所以 peaked 在
E > E_b 只能与 MESMER 的公式、WC 对照。
Mn(CO)₅Br 是 peaked、a² 1.6–1.8、SOC 257–310 cm⁻¹。产物能级在阈值附近或以上时（DFT MECP，
NEVPT2 MECP）没有隧穿区，k_ZN 与 k_LZ 差 < 1 %；NEVPT2 单点那一行产物能级比阈值低 2344 cm⁻¹，
k_ZN 比 k_LZ 高 52 %（隧穿）。WC 的 P 在阈值以上不远就超过 1（被截断），所以 k_WC 偏低或为零。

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
  3. [Ni(OAc)]⁺ D/Q：半整数自旋，用来检验 M_S 分量和式 2 的 ±M 合并；
  4. Fe(II)-卟啉 T/Q：NAST pyMECP 对 ORCA 的例子，用来检验 MECP；
  5. 从 `benchmarks/molecules/tmc_cases.txt` 取一个 100 原子以上的开壳层配合物，用来
     测 GPU 优势（ORCA 数值 Hessian 在这个尺寸下要上千次梯度）。
* **两个版本都要过。** 新模块在 GPU4PySCF 1.8.1（`barw-dev`）和 1.9.2（
  `port/gpu4pyscf-1.9.2`）上都要通过。新的 kernel 调用一律经过 `compat`。
* **先对再快**（FEATURE_TARGETS 规则 2）。SI1–SI3 先全部过 oracle，之后才报任何耗时。
* **oracle 数据的位置。** 都在 `$PSCRATCH/spin_crossing/`，不进仓库（SPINKS 的许可证
  不允许再分发）：
  * `ext/spinks_dl/SPINKS-main/examples/`：SPINKS 的 11 个例子（测试用环境变量
    `SPINKS_EXAMPLES` 指向这里）；
  * `ext/nast_dl/NAST-main/`：NAST 源码（MIT）；`ext/nast_build/nast.x` 是原版，
    `ext/nast_build_hp/nast_hp.x` 是全精度输出版（只改了 `prob.f90`、`rate.f90`、
    `rovidos.f90` 的 write 格式；测试用 `NAST_EXE` 指向它）；
  * `soc_dev/`：ORCA 6.1.1 的 SOC oracle，每个分子一个 `<mol>_2step/` 目录
    （`rohf.inp` 先算 ROHF，`soc_{e1,exact,ri1x,rijx,e1j}.inp` 再 MORead 做
    CASSCF maxiter 1 + SOC），以及在 CH₂ 上逐个试 `SOCFlags` 的 `ch2_<flags>/`；
  * `mecp_dev/ch2_hf/`：ORCA `SurfCrossOpt TightOpt` 的 CH₂ MECP；
  * `nast_runs/`：NAST 在 Mn 例子上的运行；
  * `wf_dev/ch2_orca/`：CH₂ 流程测试用的 ORCA 6.1.1 极小点、Freq、EnGrad；
  * `wf_dev/mnco5br/`：Mn(CO)₅Br 的流程运行（`run2/`、`run3/`，§4.2），从各个起点做的 MECP
    搜索（`from_*`、`follow_*`），以及 MECP 处 ORCA 两步 SOC 的 oracle（`orca_soc/`）；
  * `wf_dev/ni_oac/`：Ni 例子的流程运行（`run1/`）和 MECP 处的两步 SOC oracle（`orca_soc/`）；
    `wf_dev/mk_orca_soc_gen.py` 为任意一次运行的 MECP 生成这三份 ORCA 输入。

---

## 7. 已定事项与待确认

用户已定（2026-12-02）：

1. 做 SI8 的扩展。
2. 动力学和流程代码放在 Electrolites 里，子包 `electrolites/isc/`。
3. SOC 默认与 ORCA 对齐，精确版本作为选项。

**第 3 条已确认（2026-12-02）：默认 `method='exact'`。** 当初的建议基于"ORCA 的 SOMF 默认是 RI-SOMF(1X)"这个前提。
实测（§3.2）表明，SPINKS 用的 `SOCFlags 1,4,3,0`，也就是 ORCA 在没有 AuxJ 时
CASSCF+SOC 的默认，**本身就是精确 SOMF**（精确 Coulomb，全中心交换）。"对齐"和
"精确"因此是同一个选项。现在代码的默认是 `method='exact'`，即与 SPINKS/ORCA 对齐；
`'ri1x'`（ORCA 的 `RI-SOMF(1X)`）是便宜的选项。代价：exact 在 CPU 上是 O(N⁴)，Mn 例子
ORCA 用 12 核算了 600 s。如果更看重速度，可以把默认改成 `'ri1x'`，SOC_eff 会差 1–4%。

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

NAST 手册 v2 在 NAST 仓库的 `doc/` 里。P0 第 1–5 条和 P1 第 9 条，以及 Rooein & Varganov
*J. Chem. Phys.* **2024**, 161, 164306（磁场下的 NAST，SI8 用），都已下载到
`~/vibeqc/papers/spin-inversion/`。第 6 条（ORCA 手册的 `%rel` 一节）在 faccts.de 的
手册网页里没有找到 `SOCFlags` 的说明，改用 ORCA 自己的打印逐项确认（§3.2）。
