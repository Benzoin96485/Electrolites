# CASPT2 与 NEVPT2：现状与实现计划

2026-12-04 初稿，基于 `main` 123e348。标记沿用 KT §0：`[V]` 表示读源码或运行确认过；
`[?]` 表示凭记忆或推断，**写代码前要按 §7 的文献核对**。

参考程序：ORCA 6.1.1（`/global/common/software/m4787/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2`），
PySCF 2.13.0 / GPU4PySCF 1.8.1（`barw-dev`）。

---

## 0. 结论

1. **NEVPT2 已经有了，但只有一种。** `electrolites/nevpt2_gpu.py`（M7）是**单态 SC-NEVPT2**：
   3-RDM 和 4-RDM×ERI 收缩在 GPU 上（从不显式构造 4-RDM），8 个微扰子空间也在 GPU 上，
   比 CPU PySCF 快 15–24 倍；CAS(14,14) 用 209 s，是一张 80 GB 卡的上限 `[V]`。
   没有的部分：PC/FIC-NEVPT2、QD-NEVPT2、CAS(16,16) 及以上。
2. **CASPT2 完全没有。** 仓库里找不到，PySCF 2.13 和 GPU4PySCF 里也没有 `[V]`。
   我们手上的 TeraChem 构建也没有 CASPT2（`lib/` 里查不到相关字符串）`[V]`。
3. **订正 FEATURE_TARGETS 里的一句话。** §15（Phase 4 的局限一节）写的是“QD-NEVPT2 … 走 PySCF 的代码”，但 PySCF 2.13 的
   `mrpt/` 里只有 `nevpt2.py` 和 `dfnevpt2.py`，**根本没有 QD-NEVPT2**：只能对每个根分别做
   SC-NEVPT2 `[V]`。
4. **最关键的设计判断：两种方法共用一套 FIC 引擎。**
   * FIC-CASPT2 和 FIC/PC-NEVPT2 的一阶空间都是 8 类（算上 ± 是 13 个 case）内收缩激发
     Ê_P|0⟩，度量矩阵 S 也**完全相同**。两者只有零阶哈密顿量 H0 不同：CASPT2 用广义
     Fock 算符，NEVPT2 用 Dyall 哈密顿量。所以 S 矩阵、去线性相关、右端项和外部类积分只需
     写一次。
   * CASPT2 最贵的中间量是 Fock 收缩的 4-RDM（Molcas 叫 F3）：
     F3 ~ ⟨E_tu E_vx F̂ E_yz⟩ = ⟨E_ut T_xv | F̂ T_yz⟩，其中 T_pq = E_pq|c⟩。
     这和 `make_dm123_f3` 里 f3ca/f3ac 的结构 ⟨E_32 T_10 | V_45⟩ 一模一样，只是把 V 换成
     F̂T `[?]`。现有 GPU 内核直接复用。CASPT2 只要两组 V（T 和 F̂T），NEVPT2 要三组，所以
     CAS(14,14) 能装下，时间也应该不超过 NEVPT2。
   * FIC-NEVPT2 中最难的两类（V(−1)_a 和 V(+1)_i，即 CASPT2 的 C 和 A）要用的 n³×n³
     Dyall 矩阵，就是 PySCF `make_a16`/`make_a22` 算出来的那两个 6 指标张量 `[?]`。
     SC 变体是把它们和积分向量收缩，FIC 变体则对它们做广义本征分解。这两个张量
     `nevpt2_gpu` 已经在 GPU 上算好了。
5. **验证有可靠的参考。**
   * ORCA 6.1.1 能做的：FIC-CASPT2（实/虚能级移动、IPEA 移动）、按类给出的 CASPT2-D
     能量、MS-CASPT2、XMS-CASPT2，以及 SC/FIC/QD-NEVPT2（MS 和 QD-FIC 只有 NoRI）`[V]`。
     在 H₂O/def2-SVP CAS(4,4) 上试跑过，1 s 出结果，打印了 8 类各自的 CASPT2-D 贡献 `[V]`。
   * 另外为微小体系写一个**行列式空间的暴力参考**（§5.1），不依赖任何公式推导。
6. **推荐顺序：** R0 基础 → R1 FIC-NEVPT2 → R2 CASPT2-D → R3 完整 CASPT2 → R4 多态
   → R5 大体系和大 CAS → R6 接入。FIC-NEVPT2 的 H0 在各类之间是块对角的，不用迭代求解，
   所以先用它把共享的 S、右端项、外部积分验证掉；CASPT2 在此基础上再加 Fock B 矩阵、
   类间耦合和 PCG 求解。

---

## 1. 现状 `[V]`

| 组件 | 文件 | 状态 |
|---|---|---|
| GPU CASSCF/CASCI（DF 或精确积分，开壳层，SA） | `casscf_gpu.py`（`CASSCF`, `CASCI`, `GPUDF`） | 已有；`GPUDF.lmo(c1, c2)` 直接给出拟合因子 L[p,q,P]（已乘 V^-1/2） |
| E_rs 作用于 CI 向量块（无原子操作）、⟨T\|E\|V⟩ GEMM | `nevpt2_gpu._Excitations`, `make_dm123_f3` | 已有，行列式（α/β 字符串）表示，na ≠ nb 也行 |
| SC-NEVPT2（各子空间、DF 积分、Sijrs 用 (cv\|Q)） | `nevpt2_gpu.NEVPT` | 已有；和 PySCF 差 ≤ 1.5e-13 Eh，和 ORCA 差 3e-9（三重态）/1.4e-6（单重态） |
| ISC 流程中的 NEVPT2 单点修正 | `isc/workflow.py`（`refine='nevpt2'`） | 已有 |
| CASPT2、FIC-NEVPT2、QD-NEVPT2、MS/XMS | — | **没有** |

ORCA 默认设置和我们不一致的地方，对照时必须改掉 `[V]`（来自 `orca_casscf` 的字符串和输出）：

* `D3TPre 1e-14`、`D4TPre 1e-12`：截断 CI 向量后再算 D3 和 D4 中间量（H₂O 试跑里
  “CI space truncated: 19 -> 9 CFGs”）。要逐位比较，就设为 0。
* `D4Step`：默认是“PS approximation (factorized)”。
* `NThresh 1e-6`：去线性相关的阈值，Molcas 默认要小得多 `[?]`。
  **订正（§8）**：ORCA 6.1.1 实际按**未缩放**度量矩阵的本征值 < 1e-6 删除，
  `NThresh`、`CASPT2_thresh`、`DThresh` 都改变不了它 `[V]`。
* 轨道：“canonical for each state”。

旧的 NEVPT2 对照里单重态差了 1.4e-6，很可能就是前两条造成的 `[?]`。

---

## 2. 理论要点（实现时要用到的部分）

记号：i, j 是非活性（core）轨道，t, u, v, x, y, z 是活性轨道，a, b 是虚轨道；
o、n、v 分别是三类轨道的数目。

### 2.1 一阶空间：13 个 case

| case | 激发算符 | 振幅数 | S/B 块的维数 | 要用到的 RDM `[?]` | ORCA/NEVPT 名字 |
|---|---|---|---|---|---|
| A | E_ti E_uv | o·n³ | n³ × n³ | G1–G3，F1–F3 | ITUV / V(+1)_i |
| B± | E_ti E_uj | ~o²n²/4 ×2 | ~n²/2 | G1–G2，F1–F2 | IJTU / V(+2)_ij |
| C | E_at E_uv | v·n³ | n³ × n³ | G1–G3，F1–F3 | TUVA / V(−1)_a |
| D | E_ai E_tu，E_ti E_au | 2·o·v·n² | 2n² × 2n² | G1–G2，F1–F2 | ITUA/ITAU / V(0)_ia |
| E± | E_ti E_aj | ~o²vn/2 ×2 | n | G1，F1 | IJTA / V(+1)_ija |
| F± | E_at E_bu | ~v²n²/4 ×2 | ~n²/2 | G1–G2，F1–F2 | TUAB / V(−2)_ab |
| G± | E_ai E_bt | ~v²on/2 ×2 | n | G1，F1 | ITAB / V(−1)_iab |
| H± | E_ai E_bj | ~o²v²/4 ×2 | 1 | — | IJAB / V(0)_ijab |

* **右端项。** V|0⟩ 本身可以写成 Σ_Q W_Q Ê_Q|0⟩，所以 ⟨Φ_P|Ĥ|0⟩ = Σ_Q S_PQ W_Q，
  其中 W 只是积分的线性组合 `[?]`。各类要的积分：(ti|uv)、(ti|uj)、(at|uv)、
  (ai|tu) 和 (ti|au)、(ai|tj)、(at|bu)、(ai|bt)、(ai|bj)。都可以从 DF 张量 (pq|Q) 拼出来。
* **CASPT2 的 H0。** H0 = Σ_P P F̂ P，F̂ 是自旋平均的广义 Fock 算符：
  f = h + Σ_i(2J_i − K_i) + Σ_tu D_tu (J_tu − ½K_tu)。
  * 每个 case 内部的块是 B_P = ⟨Φ_P|(F̂ − E0)|Φ_Q⟩。
  * 不同 case 之间通过 f_ti、f_at、f_ai 耦合（约二十个耦合块，见 Andersson 1992 和 Molcas 的
    SGM 例程）`[?]`。
  * CASSCF 收敛时 f_ai = 0，但 **CASCI 参考（ISC 流程里常用）f_ai ≠ 0**，所以要按一般
    情形实现。
* **求解。** 先去线性相关：S 的特征值低于阈值的方向丢掉，把 B 变换到正交基里对角化，
  这一步给出 CASPT2-D（只保留对角）。在这个基里，带类间耦合的完整方程
  (H0 − E0)Ψ1 = −V|0⟩ 用 PCG 解，以对角部分作预条件。
* **移动（shift）。**
  * 实能级移动：分母加 ε，再对能量做 ε⟨Ψ1|Ψ1⟩ 校正（Roos–Andersson 1995）。
  * 虚能级移动：D → D + ε²/D（Forsberg–Malmqvist 1997）。
  * IPEA 移动：按活性轨道占据数修改 B 的对角元（Ghigo 2004），这个定义依赖活性空间
    取什么轨道基 `[?]`。
* **开壳层。** 参考态是自旋纯态，E_pq 不含自旋，一阶波函数自动自旋匹配。Fock 用自旋平均
  形式（IPEA 移动就是为了缓解这种做法对开壳层的系统偏差）。现有引擎本来就支持 na ≠ nb。

### 2.2 FIC-NEVPT2

* S 矩阵与 CASPT2 相同。H0 是 Dyall 哈密顿量，它在各类之间块对角，所以每类只需解一次
  广义本征问题，不用迭代。
* A 和 C 两类的 K 矩阵要用到 4-RDM×ERI，也就是 f3ca/f3ac，已经有了；其余各类最多到 3-RDM。
* PC-NEVPT2（Angeli 2002）和 ORCA 的 FIC-NEVPT2 在部分子空间的处理上可能有差别 `[?]`。
  以 ORCA 为对照，同时记录这个差别。

### 2.3 多态

* MS-CASPT2：用各态自己的 CASPT2 波函数构造 H_eff。
* XMS-CASPT2：先在模型空间里对角化 F̂ 来旋转参考态，再用同一个 H0。
* QD-NEVPT2：Angeli 2004。
* 这几种都要**态间跃迁 RDM**（G1–G3，以及 F3 或 4-RDM×ERI 的跃迁版本）。引擎要支持
  bra ≠ ket：把 T 换成 E_pq|c_I⟩，V 由 |c_J⟩ 构造。

---

## 3. GPU 设计

1. **活性空间算符串引擎**（从 `make_dm123_f3` 泛化）。
   * 输入：一组 bra 向量 T 和任意多组 V。
   * 输出：⟨E_sr T_pq | V_k⟩。
   * 内置的 V 有：T 本身、F̂T（CASPT2）、Σ_j E_xj W_aj 和 Σ_j E_jx W_aj（NEVPT2），以及
     跃迁版本。
   * 为 CAS(16,16) 加分块模式：T 和 V 按第二个指标分块，每块重新施加 E 算符。
2. **S/B 矩阵和线性代数。** n³×n³ 块到 n = 20 也只有 8000²，cupy 的 `eigh` 足够；
   G3/F3 在 n = 20 时每个约 0.5 GB。
3. **外部类（E、G、H 以及 D 的外部部分）。**
   * 积分和 σ 向量都在 GPU 上用 DF 现算（复用 `GPUDF.lmo` 和 `fastdfmp2` 的分块方式）。
   * H 类振幅有 o²v² 个，大分子装不进一张卡（o = 100、v = 1400 时约 157 GB）。H 类只通过
     f_ti/f_at 和 E/G 耦合，对角元又只是轨道能差，所以可以消掉，只留下“修饰”后的 E/G
     方程，也就是 Song–Martínez 的 supporting subspace 思路 `[?]`。G、E 类同样分块处理。
     读完 Song 2018/2020/2024 再定。
4. **PCG 求解器。** 在正交化基里迭代，每轮的 σ 由类内对角部分加类间耦合 GEMM 组成；
   收敛以残差和 Hylleraas 能量为准（与 ORCA 打印的量一致）。
5. **多 GPU（之后再做）。** 引擎的 (r, s) 循环可以按 GPU 切分，外部类按 i 或 a 分块。

---

## 4. 阶段与验收

| 阶段 | 内容 | 验收 |
|---|---|---|
| **R0** 基础 | 泛化引擎（F̂T、跃迁、分块）；暴力参考（§5.1）；配好 ORCA 精确对照的输入模板 | 引擎在随机 CI 和 Fock 上与 PySCF `fci.rdm` 的显式 4-RDM 收缩一致到 1e-12 |
| **R1** FIC-NEVPT2 | 13 个 case 的 S，去线性相关，右端项，Dyall K 矩阵；单态 | 与暴力参考一致到 1e-10；与 ORCA FIC_NEVPT2（NoRI，D3/D4TPre = 0）一致到 1e-8；SC 部分与现有 `nevpt2_gpu` 一致 |
| **R2** CASPT2-D | Fock B 矩阵（G1–G3、F1–F3）；不含类间耦合 | 每一类的 dE 与 ORCA 打印的 CASPT2-D 分类值一致到 1e-8 |
| **R3** CASPT2 | 类间耦合、PCG、实/虚/IPEA 移动；精确积分和 DF 两种；闭壳层和开壳层 | 与暴力参考一致到 1e-10；与 ORCA FIC_CASPT2 一致到 1e-8（IPEA 取 0 和 0.25，各种移动都测）；CH₂ 单/三重态，Cr₂ 测能级移动 |
| **R4** 多态 | 跃迁 RDM，MS/XMS-CASPT2，QD-NEVPT2（SC 和 FIC）；SA-CASSCF 参考 | 与 ORCA MS/XMS/QD-NEVPT2（NoRI）一致到 1e-8 |
| **R5** 规模 | 外部类的 DF 分块和消元，CAS(16,16) 分块，剖析之后把剩下的主机 einsum（a3–a25）搬到 GPU | 计时表（见下）；内存曲线 |
| **R6** 接入 | `features.py` 注册 `caspt2`；`isc` 增加 `refine='caspt2'`；README 和本文档的结果节 | ISC 的 CH₂ 流程测试通过 |

计时体系，覆盖有机分子和过渡金属（遵守“优化要在不同体系上都成立”）：

* p-benzyne：CAS(10,10)、(12,12)、(14,14)；
* 二茂铁：CAS(10,10)；
* Mn(CO)₅Br：CAS(8,8)（ISC 的例子），def2-SVP 和 def2-TZVP；
* 一个 Fe(II) 卟啉模型的自旋态。

对照对象是 ORCA 6.1.1 的 CPU 计算（32 和 128 核，RI 与 NoRI 都跑）。目标是 CAS(14,14) 的
CASPT2 时间不超过同一 CAS 的 NEVPT2。

---

## 5. 验证

### 5.1 行列式空间的暴力参考（只用于测试）

用于微小体系，例如 H₂O/STO-3G、N₂/6-31G 加冻芯、CH₂/6-31G，全部轨道不超过约 12 个。

1. 对每个 case 的每个激发算符，在**全部轨道**的 FCI 行列式空间里显式构造 Ê_P|0⟩。
   E_pq 用 PySCF 的 `fci` 字符串工具施加。
2. 直接算出 S = ⟨Φ|Φ⟩、B = ⟨Φ|(F̂ − E0)|Φ⟩ 和 ⟨Φ|Ĥ|0⟩，然后求解。
3. 把 F̂ 换成 Dyall 哈密顿量就得到 FIC-NEVPT2；只保留每个类的对角块就得到 CASPT2-D。

这样得到的是不依赖任何公式推导的标准答案，每一类、每一个耦合块都能单独对照。

### 5.2 ORCA

* 统一使用 NoRI、`D3TPre 0`、`D4TPre 0`，`NThresh` 与我们的阈值一致，冻芯设置也一致。
* 用 ORCA 打印的 CASPT2-D 分类能量逐类定位问题。
* 如果还想要一个独立的参考，可以用 conda-forge 装 OpenMolcas。这一项可选，要不要装由你决定。

---

## 6. 风险与未定事项

1. **公式量大。** 13 个 case 的 S/B 加上约二十个耦合块，推导出错的概率高。
   办法是每一块都和 §5.1 的暴力参考比；参考程序只用来对照约定（阈值、轨道、IPEA 的定义）。
2. **线性相关阈值的约定不同。** ORCA 实际用未缩放度量 1e-6（§8），与 Molcas 不同，会造成 1e-6 Eh 量级的
   差别。对照时阈值必须一致。
3. **IPEA 移动依赖活性轨道的选取。** （订正见 §8：ORCA 用的是自然轨道，不是 canonical 轨道。）原计划：默认跟 ORCA 一样用各态的 canonical 轨道
   （活性块对角化后，用 `transform_ci_for_orbital_rotation` 旋转 CI）。通用 f_tu 的写法留作内部自检。
4. **大分子的 H/G/E 内存。** 见 §3.3；方案在读完 Song–Martínez 之后再定。
5. **CASPT2 解析梯度不在本计划内。** 如果以后要做 CASPT2 层次的 MECP 或优化，要另立
   计划（相关文献见 §7 P2）。

---

## 7. 需要的文献

建议放在 `~/vibeqc/papers/mrpt2/`。DOI 都已在网上核对过，标 `[?]` 的除外。

**P0：开始写 R1–R3 之前必须要**

1. K. Andersson, P.-Å. Malmqvist, B. O. Roos, A. J. Sadlej, K. Wolinski, *J. Phys. Chem.* **94**, 5483 (1990)。doi:10.1021/j100377a012
2. K. Andersson, P.-Å. Malmqvist, B. O. Roos, *J. Chem. Phys.* **96**, 1218 (1992)。doi:10.1063/1.462209
   （各 case 的 S、B 和耦合公式）
3. C. Kollmar, K. Sivalingam, Y. Guo, F. Neese, *J. Chem. Phys.* **155**, 234104 (2021)。doi:10.1063/5.0072129
   （ORCA 实现，避免高阶 RDM；ORCA 是我们的对照）
4. C. Angeli, R. Cimiraglia, J.-P. Malrieu, *J. Chem. Phys.* **117**, 9138 (2002)。doi:10.1063/1.1515317
   （不含自旋的 SC/PC-NEVPT2 公式）
5. G. Ghigo, B. O. Roos, P.-Å. Malmqvist, *Chem. Phys. Lett.* **396**, 142 (2004)。doi:10.1016/j.cplett.2004.08.032（IPEA 移动）
6. N. Forsberg, P.-Å. Malmqvist, *Chem. Phys. Lett.* **274**, 196 (1997)（虚能级移动；DOI 未核实 `[?]`）
7. B. O. Roos, K. Andersson, *Chem. Phys. Lett.* **245**, 215 (1995)（实能级移动；DOI 未核实 `[?]`）

**P1：R4（多态）和 R5（大体系）之前要**

8. J. Finley, P.-Å. Malmqvist, B. O. Roos, L. Serrano-Andrés, *Chem. Phys. Lett.* **288**, 299 (1998)。doi:10.1016/S0009-2614(98)00252-8（MS-CASPT2）
9. T. Shiozaki, W. Győrffy, P. Celani, H.-J. Werner, *J. Chem. Phys.* **135**, 081106 (2011)（XMS-CASPT2；DOI 未核实 `[?]`）
10. A. A. Granovsky, *J. Chem. Phys.* **134**, 214113 (2011)（XMCQDPT2；DOI 未核实 `[?]`）
11. S. Battaglia, R. Lindh, *J. Chem. Theory Comput.* **16**, 1555 (2020)。doi:10.1021/acs.jctc.9b01129（XDW/RMS-CASPT2）
12. C. Angeli, S. Borini, M. Cestari, R. Cimiraglia, *J. Chem. Phys.* **121**, 4043 (2004)。doi:10.1063/1.1778711（QD-NEVPT2）
13. C. Angeli, R. Cimiraglia, S. Evangelisti, T. Leininger, J.-P. Malrieu, *J. Chem. Phys.* **114**, 10252 (2001)。doi:10.1063/1.1361246（NEVPT2 原始文献，Dyall H0）
14. C. Song, T. J. Martínez, *J. Chem. Phys.* **149**, 044108 (2018)。doi:10.1063/1.5037283（supporting subspace + THC）
15. C. Song, T. J. Martínez, XMS-CASPT2 的 supporting subspace 版本 (2020)。doi:10.1063/5.0007417
16. C. Song, 不含自旋的 supporting subspace XMS-CASPT2, *J. Chem. Phys.* (2024)。doi:10.1063/5.0192478

**P2：可选**

17. C. Kollmar, K. Sivalingam, F. Neese, *J. Chem. Phys.* **152**, 214110 (2020)。doi:10.1063/5.0010019（CASPT2-K）
18. P. Celani, H.-J. Werner, *J. Chem. Phys.* **112**, 5546 (2000)（Molpro 的 RS2C，可以解释 Molpro 与 Molcas 的 CASPT2 为什么不同）
19. “Efficient multireference perturbation theory without high-order reduced density matrices”, *J. Chem. Phys.* **153**, 164120 (2020)。doi:10.1063/5.0023353（arXiv:2008.00220；作者未核实 `[?]`）
20. A. Yu. Sokolov 的综述 “Multireference perturbation theories based on the Dyall Hamiltonian”, arXiv:2401.11262
21. CASPT2 解析梯度：MacLeod & Shiozaki (arXiv:1501.02780)，Vlaisavljevich & Shiozaki (arXiv:1606.01273)

---

## 8. 进展（2026-12-04）

### 8.1 R0 完成 `[V]`

* `electrolites/mrpt2_ref.py`：全轨道行列式空间的暴力参考（FIC-CASPT2、FIC-NEVPT2，
  CASPT2-D 按类）。与 ORCA 一致到 ≤ 9e-9（`tests/test_mrpt2_ref.py`）。实/虚能级移动的
  能量修正**符号订正为负**（Hylleraas 泛函：V·c − ε|c|²，V·c − ε² Σ c²/D）——ORCA 打印的
  “Real/Im. shift correction” 都是负的。
* `electrolites/mrpt2_sym.py`：不含自旋的算符代数，把 ⟨P|Ô|Q⟩ 化成活性空间算符串乘外部积分；
  S、CASPT2 的 H0（81 个类对，含耦合）、Dyall H0、右端项都与暴力参考一致到 ≤ 2e-13
  （`tests/test_mrpt2_sym.py`）。新增 `contract_terms`：把化简结果直接用 numpy/cupy einsum
  收缩（δ 合并成共享指标，DF 时 (pq|rs) = Σ_P L L），生产代码就跑它，不再手写公式。

### 8.2 R2 + R3 完成：`electrolites/caspt2_gpu.py` `[V]`

`CASPT2(mc).kernel()`，参考可以是 PySCF 或 `casscf_gpu` 的 CASSCF/CASCI（SA 用 `root`）。

* 活性算符串（`active_strings`）：canonical 活性轨道下 F̂ = Σ ε_w E_ww 在行列式上是对角的，
  所以 {1, E, EE, EEE, F, FE, FEE, EFE, EFEE} 全部是点积或每个 (r,s) 一次 GEMM：
  ⟨T_pq|E_rs|V_k⟩，V ∈ {T, D·T}。
* 类内 S 和 H0 − E0 只通过 Δ = Σε_粒子 − Σε_空穴 依赖外部指标：在一个外部“模型空间”
  （1–2 个芯/虚轨道、外部 Fock 为 0）上用 `contract_terms` 算一次活性矩阵，再按子情形
  （A、C、D；B/F/E/G 的不同对与相同指标；H 的四种）对角化。
* 右端项、耦合 σ（f_ti、f_at、f_ai）都是 `contract_terms` 作用在原始振幅数组上；
  耦合方程在各子情形的正交本征基里用 PCG 求解，CASPT2-D 解作初值，5–12 次迭代收敛。
* 精确积分（小体系，全 MO ERI）或 DF（`GPUDF.lmo` 给各空间对的 L）。

验证（`tests/test_caspt2_gpu.py`，0 失败）：

| 对照 | 结果 |
|---|---|
| 暴力参考，CH₄ CASCI(4,4) 单/三重态 | CASPT2-D 每类 ≤ 1e-15，耦合 CASPT2 ≤ 1.5e-12，实移动（耦合）、实/虚移动（CASPT2-D）≤ 1e-12 |
| ORCA，CH₂ 三重态 CAS(4,4)/STO-3G | 无移动 3.5e-9，实移动 0.2 2.9e-9，虚移动 0.2 3.5e-9，IPEA 0.25 −3.8e-7 |
| ORCA，CH₂ 三重态 CAS(4,4)/cc-pVDZ | 无移动 7e-9，IPEA −7.0e-7 |
| ORCA，N₂ CAS(6,6)/cc-pVDZ | 无移动 3.5e-9，IPEA 1.6e-6（ORCA 自己的 π 轨道朝向是任意的） |
| ORCA FrozenCore（N₂ 冻 2 个，CH₂/cc-pVDZ 冻 1 个） | 5e-10，8e-9 |
| DF vs 精确积分（同一组轨道，JK-fit 辅助基） | 1.3e-5 |

ORCA 对照中查清的约定（都写进了模块文档）：

1. **去线性相关**：ORCA 删除未缩放度量矩阵本征值 < 1e-6 的方向，与 `NThresh` 无关
   （N₂ 的 A/C 秩 194 与 ORCA 打印的 “Skipped” 一致，能量差 5e-9）。默认 `metric='orca'`；
   `metric='molcas'` 是缩放度量 1e-8 加范数 1e-10。
2. **自旋投影**：行列式 CI 的自旋污染（~1e-7）会落进近零方向，三重态 A 类差到 1e-5 Eh，
   而且随 CASSCF 收敛程度跳动。CASPT2 前先把 CAS 向量投影到目标自旋（`spin_project`），
   之后与 ORCA 一致，也不再随收敛阈值变化。
3. **IPEA**：
   * 活性指标用**自然轨道**（ORCA 的 CASSCF 末轨道），不用 canonical 轨道（差 2e-5）；
   * 移动加在原始函数的对角上，结果依赖原始基：E、G 用 ± 组合（精确一致），B、F 的不同对用
     普通基、相同指标块去掉重复函数（B、F 差 ≤ 4e-7；Molcas 式 ± 的 F 差 2e-4）；
   * 简并轨道（N₂ 的 π）旋转会让 IPEA 能量每次运行差 1e-5：现在按 occupation → Fock →
     二阶矩 x²+2y²+3z² 固定朝向，随机旋转活性空间后结果逐位相同。

计时（A100-40GB，login 节点，DF）：N₂ CAS(6,6)/cc-pVDZ 1.3 s，N₂ CAS(10,10)/cc-pVTZ 2.1 s，
苯 CAS(6,6)/cc-pVTZ（264 个基函数）4.4 s。

### 8.3 R1 完成：`electrolites/fic_nevpt2_gpu.py` `[V]`

`FICNEVPT2(mc).kernel()` 给出 FIC-NEVPT2（= ORCA 的 FIC-NEVPT2 / PC-NEVPT2），顺带给出
SC-NEVPT2（`e_corr_sc`）。除 H0 外全部复用 `caspt2_gpu`：一阶空间、右端项、子情形、
去线性相关、模型空间求类内矩阵。

* Dyall H0 没有类间块；canonical 芯/虚轨道下
  ⟨P|H_D − E0|Q⟩ = ⟨P|H_act|Q⟩ − e_H⟨P|Q⟩ + Δ⟨P|Q⟩。
* `mrpt2_sym.dyall_terms` 把 ⟨P|H_act|Q⟩ 化成 ⟨E H E⟩、⟨E H E E⟩ 和 A、C 类里带 ERI 的
  4-E 串。后者由 `fold_g4` 改写成 3-E 串加 ⟨E E Y⟩、⟨E E Z⟩：
  Y_fx = Σ_y E_xy W_fy，Z_fx = Σ_y E_yx W_fy，W_fy = Σ (wz|fy) E_wz（就是 SC-NEVPT2 的
  f3ca/f3ac 中间量），**不需要 4-RDM**。
* `caspt2_gpu.dyall_strings`：所有 6 指标串都是 ⟨T_pq|E_rs|V⟩，V ∈ {T, H·T, Y|c⟩, Z|c⟩}
  （H·T 用 `fci_gpu` 的 GPU σ）。
* SC-NEVPT2 是同一组子情形里每个外部指标组合只取一个函数（H|0⟩ 的投影）：
  E2 = −Σ_e N_e² / Σ_k (b_k + Δ_e) v_ek²。投影要用到度量矩阵几乎全部的值域（PySCF、ORCA
  的 SC 都不求逆），所以 SC 用自己的本征基，阈值 `sc_thresh = 1e-10`（未缩放）：沿用 FIC
  的 1e-6 时，H₄ 第二个态的 F 类与 ORCA 差 1e-7。
* 不假定 CAS 向量是 H_act 的精确本征矢：紧挨 |0⟩ 的 H 保留成 ⟨H E…⟩ 串（`dyall_terms`
  默认 `h_eigen=False`），否则 CI 残差 ~1e-6 的激发态 E2 会差 1e-7（多根 CASCI 的暴力对照
  里发现的）。

验证（`tests/test_fic_nevpt2_gpu.py`，0 失败；`tests/test_mrpt2_sym.py` 加了折叠后的 Dyall 块，
≤ 1.7e-13）：

| 对照 | 结果 |
|---|---|
| 暴力参考，CH₄ CASCI(4,4) 单/三重态 | 每类 ≤ 5e-17 |
| SC 部分 vs PySCF `mrpt.NEVPT` | CH₄ 4e-16，CH₂ 三重态 cc-pVDZ 2e-9 |
| ORCA FIC-NEVPT2，STO-3G：CH₂ 三重态 CAS(2,2)/(4,4)，H₂O CAS(2,2) | 2e-10、6e-9、5e-9 |
| ORCA FIC-NEVPT2，CH₂ 三重态 CAS(4,4)/cc-pVDZ | 1.1e-8 |
| ORCA FIC-NEVPT2，N₂ CAS(6,6)/cc-pVDZ，全相关 / FrozenCore | 6e-9 / 6e-9 |
| DF vs 精确积分 | 1.0e-5 |

* ORCA 的 FIC-NEVPT2 用的去线性相关约定与 CASPT2 相同（未缩放度量 1e-6）：换成缩放
  度量，CH₂ 的 F 类差 1.5e-5。
* 与 ORCA 的分类能量差到 5e-8（正负抵消，总能量 ≤ 1.1e-8）。CASPT2-D 的分类值也差这么多，
  而 H 类只依赖轨道，所以是两边 CASSCF 轨道的细微差别，不是公式问题。
* 对称分子上 SC 的数值依赖简并芯/虚轨道的朝向（SC 的微扰函数按外部轨道定义，对简并轨道
  的旋转不是不变的）：N₂ 上 PySCF、`nevpt2_gpu` 和这里三者两两差 5e-7–3e-6。FIC 没有这个问题。

计时（A100-40GB，DF）：N₂ CAS(10,10)/cc-pVTZ 1.2 s，苯 CAS(6,6)/cc-pVTZ 1.7 s。

### 8.4 R4 完成：`electrolites/mrpt2_multistate.py` `[V]`

* `MSCASPT2(mc)`：MS-CASPT2（Finley 1998）。各态自己的单态 CASPT2（该态的 Fock 和 canonical
  轨道），H_eff[I,J] = E_J δ_IJ + ⟨I|H|Ψ_J^(1)⟩，再对称化。
* `MSCASPT2(mc, xms=True)`：XMS-CASPT2（Shiozaki 2011，单态单参考收缩，与 Molcas 相同）。
  先在模型空间里对角化态平均 Fock 来旋转参考态，各态 H0 都用态平均密度，
  H_eff[K,L] = ⟨K̃|H|L̃⟩ + ⟨K̃|H|Ψ_L^(1)⟩。
* `QDNEVPT2(mc)`：QD-NEVPT2（Angeli 2004）Van Vleck 形式，H_eff = diag(E) + (B + Bᵀ)/2，
  B[I,J] = Σ_μ ⟨I|H|μ_J⟩⟨μ_J|H|J⟩/(E_J⁰ − E_μJ)。默认用 SC 微扰函数（= ORCA 的
  `QDType QD_VanVleck`），`contraction='fic'` 用 FIC 一阶波函数。
* 非对角元全是“态间右端项”⟨P_J|H|I⟩：`caspt2_gpu.transition_strings`（跃迁 1–3 RDM）加
  单态同一套 `rhs_terms`，在 J 的轨道里算，|I⟩ 先转到 J 的活性轨道（`CASPT2._uact`）。
  `CASPT2.fock_dm_ao` 可以指定构造 Fock 的活性密度（XMS 用态平均）。

验证（`tests/test_mrpt2_multistate.py`，0 失败）：

| 对照 | 结果 |
|---|---|
| 暴力参考（全空间一阶波函数，⟨I|H|Ψ_J^(1)⟩ 用全空间 σ），CH₄ 三根 CASCI(4,4) | MS-CASPT2 4.5e-12，XMS-CASPT2 4.6e-12，QD-NEVPT2(FIC) 1.8e-13 |
| ORCA，CH₂ 单重态 SA-3 CASSCF(4,4)/cc-pVDZ，逐根单态 CASPT2 / FIC / SC | ≤ 2e-8 |
| ORCA QD-NEVPT2（SC），CH₂ 两个几何、近正方形 H₄ SA-2（非对角元 4e-3 Eh） | 能量 ≤ 2e-8；非对角元与 ORCA 打印的 6 位小数一致 |

* ORCA 对态平均参考的每个态都重新 canonical 化（“canonical for each state”），我们默认
  也是这样，逐根一致到 2e-8。
* ORCA 6.1.1 的 FIC_CASPT2 没有 MS/XMS（`QDType` 只接受 SC-NEVPT2；`XMS_CASPT2` 这个值
  在 FIC_CASPT2 下报错），所以 MS/XMS-CASPT2 只有暴力参考对照。要外部对照可以装 OpenMolcas。
* PySCF 的 SA-CASSCF 在 H₄ 上会落到比 ORCA 高的解；测试里用最小基 CASSCF 投影作初猜。

### 8.5 R5 规模（部分完成）`[V]`

**耦合 σ 走 cuTENSOR**（`mrpt2_sym.contract_terms`）。每项里最大的张量直接交给一次 cuTENSOR
收缩（beta = 1，累加进结果），其余小张量先用 einsum 收缩。这样不再为 o²v² 张量做转置拷贝，
也不产生结果大小的临时数组。缺某个输出指标的项先算小张量，再广播进结果；外积型的项按 flop
判据退回 einsum。另加了两个参数：`result=` 原地累加，`restrict=` 把某个指标限定在一个区间
（H 类分块要用）。

**设置和内存池。** 子情形的下标数组缓存在 GPU 上（int32），真实子情形跨 `_subspaces` 调用
复用（SC 那一遍不用重建），能量分母在 GPU 上算。kernel 运行期间所有分配都走 CuPy 内存池：
gpu4pyscf 把大于 100 MB 的块直接交给 cudaMalloc/cudaFree，这两个调用会同步。

**H 类按虚轨道分块，并从方程里消掉**（`h_class='blocks'`）。默认 `'auto'`：存 H 要超过空闲
显存一半时自动分块。

* 消元：x_H = −D_H⁻¹(v_H + C_HR x_R)。PCG 只解其余类的 Schur 补方程
  (A_RR − C_RH D_H⁻¹ C_HR) x_R = −(v_R − C_RH D_H⁻¹ v_H)。
* 每次 σ 按第一个虚指标 a 分块扫一遍 H。右端项和 C_HR x 都用 `restrict` 只算当前块；H 的
  子情形（a<b 或 a=b，乘 i<j 或 i=j）在稠密块上按区域逐元素做 W D⁻¹ Wᵀ，然后 C_RH 回传。
  H 的 o²v² 向量一个都不存。
* FIC/SC-NEVPT2 的 H 类也分块直接求和。MS/XMS-CASPT2 和 QD-NEVPT2 的 H 部分（跃迁右端项
  点乘 x_H）同样在分块扫描里算。

**活性串流式计算**（`caspt2_gpu._string_engine`）。⟨T_pq|E_rs|V_kl⟩ 的 V 按 kl 分块现算
（CASPT2 是 T、D·T；Dyall 是 T、H·T、Y、Z），bra 的 T 每块重建。这样任何时候都不用同时
存一整族 n²×N_det 向量（CAS(14,14) 每族 18.5 GB）。小 CAS 一块就装下，做法和原来相同。

**简并芯/虚轨道的朝向。** 二阶矩 x²+2y²+3z² 之后，再用四阶矩 x⁴+2y⁴+3z⁴（分开 δ 对）和
带权 AO 算符（分开剩下的，例如 φ 对）。

* 原来 N₂ 的 δ 虚轨道朝向是随机的，SC-NEVPT2 的 F 类每次运行差约 1e-7；现在逐位重复。
  FIC 只因去线性相关阈值动了 2e-8。
* PySCF 的 Srs(−2) 即使用我们这组轨道、CI 收敛到 1e-16，每次运行也差约 2e-6（它自己
  canonical 化时的朝向），其余各类与我们一致到 1e-9。

验证（四个测试文件全部 0 失败）：

| 对照 | 结果 |
|---|---|
| 全部项走 cuTENSOR（`CUTENSOR_MIN = 0`）vs einsum：CASPT2 暴力参考体系（含移动）、DF N₂；NEVPT2 DF N₂ | ≤ 1e-14 |
| H 类分块 vs 存储：所有 ORCA 体系（含实/虚/IPEA 移动、冻芯）和 DF N₂，CASPT2 与 FIC/SC-NEVPT2 | CASPT2 每类 ≤ 6e-14（DF N₂ 4e-13），NEVPT2 ≤ 1.3e-16 |
| H 类分块：MS/XMS-CASPT2、QD-NEVPT2（SC/FIC），扭曲甲醛三根 CASCI(4,4)，耦合 2–4e-5 Eh | H_eff ≤ 1.7e-13 |
| 流式串（强制多块）vs 一块：随机 CI，CAS(6,6)、(7,7)，CASPT2/Dyall/跃迁串 | 相对 ≤ 1.4e-15 |

计时（A100-80GB 独占，两边用同一个 CASSCF）：萘 CAS(10,10)/cc-pVTZ，412 个基函数，DF。

| | R4 | R5 |
|---|---|---|
| CASPT2（13 次 PCG） | 44.5 s（solve 35.1 s） | 6.3 s（solve 3.0 s） |
| FIC+SC-NEVPT2 | 7.7 s | 3.2 s |

两边能量一致到 1e-10。H 类分块（每块 32 个虚轨道）时，CASPT2 峰值显存从 21 GB 降到 12 GB，
solve 从 3.2 s 变成 5.2 s。

CAS(14,14) 的活性串（随机 CI，N_det = 1.2e7）：CASPT2 75 s，峰值 44 GB；Dyall
147 s，峰值 50 GB。原来的写法 CASPT2 要同时存 3 族（55 GB），Dyall 要存 4 族（74 GB）再加工作区。

p-benzyne CAS(14,14)/def2-SVP 端到端：104 个基函数，DF，参考是 RHF 轨道上的 GPU CASCI，
A100-80GB。

| | 时间 | 峰值显存 |
|---|---|---|
| FIC-CASPT2 | 93 s（其中串 72 s） | 45 GB |
| FIC+SC-NEVPT2 | 173 s（其中串 148 s） | 50 GB |
| `nevpt2_gpu` 的 SC-NEVPT2（对照） | 211 s | — |

SC 部分与 `nevpt2_gpu` 差 2.0e-8，几乎全在 C 类（PySCF 的 Sr(−1)′，2.85e-8）。

* 原因是 CI 收敛。默认 `conv_tol` 1e-10 时残差阈值是 1e-5；PySCF 的 Sr 公式假定 CAS 向量是
  H_act 的精确本征矢，我们不假定（§8.3）。
* CI 收紧到残差 1e-9 后，C 类差 1.5e-11，总量差 1.4e-9。
* 同样收紧 CI，我们的 C 类只动了 1.2e-8，PySCF 的动了 4.1e-8。

### 8.6 R6 接入 `[V]`

* `features.py` 注册 `caspt2`、`fic_nevpt2`、`mrpt2_multistate`。
* `isc` 流程的单点修正多了 `refine='caspt2'` 和 `'fic-nevpt2'`：CASSCF 与 `'nevpt2'` 完全
  相同（活性空间 SOMO / AVAS CAS(N,N) / 手给，S² 惩罚的回退也一样），之后接 FIC-CASPT2 或
  FIC-NEVPT2。`refine_options` 新增 caspt2_ipea、caspt2_shift、caspt2_imag_shift（默认 0，
  即 ORCA 默认）和 caspt2_nfrozen / nevpt2_nfrozen。输出多了 `e_pt2`、`pt2`；CASPT2 还给
  参考权重和所用的移动值，FIC-NEVPT2 顺带给 `e_sc_nevpt2`。
* 验证（`tests/test_isc_workflow.py`）：CH₂ 三重态极小点上流程的 CASPT2（IPEA 0.25）和
  FIC-NEVPT2 与同一 CASSCF 上手算一致；FIC 那一遍的 SC-NEVPT2 在所有点上与 `refine='nevpt2'`
  一致；能垒由修正后的能量给出。
* 同一测试里原有的 `refine_active='avas'` 那一项时过时不过（5 次运行 3 次失败），与这次改动
  无关（CASSCF 这段代码自 c5631e5 没动过）。原因如下。
  * CH₂ 单重态在 MECP 上用的是 CAS(6,6)，N = 6 来自三重态的 AVAS 数。这要 3 个活性虚轨道，
    但单重态 RHF 只有 2 个虚轨道带 C 2p 权重。
  * 截断处权重并列（`avas_margin` = 2.6e-16），第 3 个活性虚轨道取的是 eigh 在零权重简并块
    里的任意向量，随线程数等变化。
  * CASSCF 于是落到不同的解（−38.9515 / −38.9413 Eh），或者 100 次宏迭代不收敛。
  * 要修得在零权重的轨道里定一个确定的选法（例如按轨道能量），这是 ISC 那边的设计决定。

### 8.7 第二轮：原 §8.7 的剩余项 `[V]`

**XDW-CASPT2 / RMS-CASPT2**（Battaglia–Lindh 2020，`MSCASPT2(mc, xms=True, zeta=...)`）。

* 先做 XMS 旋转，再在旋转后的态上做 MS-CASPT2。每个态的 Fock 用动态加权密度
  D_K = Σ_L w_KL D̃_L，其中 w_KL = exp(−ζ d_KL²) / Σ_M exp(−ζ d_KM²)，d_KL = ⟨K̃|H|K̃⟩ − ⟨L̃|H|L̃⟩。
* ζ → 0 是 XMS-CASPT2。`zeta=np.inf` 是 RMS-CASPT2：每个旋转态用自己的密度，只有严格简并的态才平分权重。
* ζ 的单位是 Eh⁻²，Battaglia–Lindh 推荐 50。

**XMS-CASPT2 的 MS-MR 收缩**（Shiozaki 2011 式 6–10，BAGEL 的默认，`MSCASPT2(mc, xms=True, msmr=True)`）。

* 一阶空间是所有旋转参考态的 FIC 函数 E_P|M̃⟩ 的并集，H0 = Σ_N |Ñ⟩f_NN⟨Ñ| + QfQ，f 是态平均 Fock。
  态 N 的方程是 ⟨E_P L̃|f − E0_N|Ψ_N^(1)⟩ + ⟨E_P L̃|H|Ñ⟩ = 0，其中 E0_N = ⟨Ñ|f|Ñ⟩。
* 有效哈密顿量是 H_eff[M,N] = ⟨M̃|H|Ñ⟩ + (⟨M̃|H|Ψ_N^(1)⟩ + ⟨Ψ_M^(1)|H|Ñ⟩)/2 − δ_MN·shift·⟨Ψ_N^(1)|Ψ_N^(1)⟩。
* 所有态共用态平均 Fock 的 canonical 轨道，所以活性 Fock Σ ε_w E_ww 在行列式上对每个态都是对角的。
  每个子情形的并集（函数个数是单态的 m 倍）只对角化一次；各态只差分母里的 E0_N。
* 并集内的 S 和 ⟨E_P M̃|f|E_Q L̃⟩ 就是单态公式，只是把串换成跃迁串。
  * `_half_transition_strings(bra, ket)` 给出 E、EE、EF、EEF、EFE、EEE、EEFE、F 和重叠。
  * 反过来的那一半用转置得到：FE = (EF^{LM})ᵀ，FEE、EFEE 同理。
  * `transition_active_strings` 把它们拼成带前导 (m, m) 态指标的整套。
* `contract_terms(pair=(bra, ket))` 给每个串加上前导态指标，右端项和类间 σ 都对所有态对一次收缩完。
* 所有态在一次 PCG 里一起解，每个态有自己的 α、β。
* H 类在态之间块对角（S = δ，F = F_MM δ），所以照样分块消元。态对 (N, M) 的分母多一个偏移 E0_M − E0_N。
* 只做了 XMS（不带 ζ）。IPEA 移动会报 `NotImplementedError`，因为 IPEA 依赖各态的密度。

验证（`tests/test_mrpt2_multistate.py`，0 失败）：

| 对照 | 结果 |
|---|---|
| 暴力参考，CH₄ 三根 CASCI(4,4)：XDW 按定义逐态求解；MS-MR 每类取并集、正交化后在全空间求解 | XDW 9.3e-12（非对角权重 0.02–0.49），RMS 3.1e-12；MS-MR 9.2e-14，实移动 0.2 时 1.2e-13，CASPT2-D 1.4e-14 |
| MS-MR 与 SS-SR XMS 的差 | 4.6e-5 Eh，确认两种收缩确实不同 |
| H 类分块 vs 存储：MS-MR 加虚移动 0.1，扭曲甲醛三根 CASCI(4,4) | H_eff 7.1e-14（耦合 4.2e-5 Eh） |

**活性串提速**（`caspt2_gpu._string_engine`）。

* **转置对称。** R_T[kl,s,r,pq] = R_T[pq,r,s,kl]。由 [F, E_rs] = (ε_r − ε_s)E_rs 可得
  R_D[kl,s,r,pq] = R_D[pq,r,s,kl] + (ε_r − ε_s) R_T[pq,r,s,kl]。
  所以只算 r ≤ s，另一半由 `_transpose_fill` 填上。CASPT2 串和同一个态的半跃迁串都用这个对称。
* **一次 GEMM。** 各 V 族叠成一个 (n_fam·kk, N_det) 矩阵，⟨T_pq|E_rs|·⟩ 对所有族一次 GEMM 算完。
  V 直接写进这个矩阵（`_t_block(out=)`、`_apply_h(out=)`）。
* **块大小。** 串最多用空闲显存的 75%（`STRING_MEMORY`），各块大小相等。
* Dyall 串的 Y、Z 族没有这种对称，只拿到合并 GEMM 的好处。
* 验证：与旧引擎比，随机 CI、CAS(8,8)、一块和强制多块，差 ≤ 1.4e-14。
  `tests/test_caspt2_gpu.py` 新增 CAS(6,6) 上与稠密 E_pq 矩阵的直接对照：单态串 1.3e-15，跃迁串 1.8e-15。

CAS(14,14) 随机 CI（N_det = 1.2e7，A100-80GB，CuPy 内存池）：

| | §8.5 | 现在 |
|---|---|---|
| CASPT2 串 | 75 s，峰值 44 GB | 29 s，峰值 47 GB |
| Dyall 串 | 147 s，峰值 50 GB | 113 s，峰值 62 GB |

p-benzyne CAS(14,14)/def2-SVP 端到端，设置同 §8.5。能量逐位不变：CASPT2 E2 −0.7518489917；
FIC-NEVPT2 −0.7250400699，SC −0.7214423132。

| | §8.5 | 现在 |
|---|---|---|
| FIC-CASPT2 | 93 s（串 72 s），45 GB | 49 s（串 29 s），52 GB |
| FIC+SC-NEVPT2 | 173 s（串 148 s），50 GB | 139 s（串 114 s），62 GB |

峰值显存变高，是因为块变大了。块大小按空闲显存定，所以 40 GB 卡上会自动切成更多块。

**子情形下标在 GPU 上构造**（`_subcases(..., xp=cp)`）。按萘 CAS(10,10)/cc-pVTZ 的尺寸（nc 29，nv 373）：

* H 类从 0.91 s 降到 0.25 s，G 类从 0.45 s 降到 0.16 s。
* 下标数组与原来逐个相同。
* MS-MR 的并集子情形也用这套。

**订正：L_vv 从来没有构造过。** 用钩子记录 `_DFERI` 的调用：CASPT2 和 FIC-NEVPT2 只取
L_aa、L_ac、L_ca、L_cc、L_va、L_vc。外部类的 (ai|bj) 型积分都用 L_va、L_vc 现算。
最大的块是 L_vc（nv·nc·naux）。原 §8.7 那句是错的。

**G 类没有分块，仍然整块存。**

* H 能从方程里消掉，是因为 H 在自己的子情形基里是对角的，而且只和别的类耦合。
* H 和 G 通过芯–活性 Fock f_ti 耦合。H 的第一个虚指标 a 的那一块，要用到 G 里 a 出现在任一位置的元素（a↔b 交换）。
* 要把 G 也消掉，G+H 联合块就不再对角，得做内层迭代，并不比现在省。
* G 的大小是 H 的 n/o 倍（n 活性，o 芯）。萘 CAS(10,10)/cc-pVTZ 上一个 G 向量（±合计）是 0.32 GB。
  到 100 个芯轨道、1000 个虚轨道、CAS(14,14) 时是 11 GB，PCG 要存约 5 个这样的向量。
* 再往大走，要把 PCG 向量的 G 部分放到主存（pinned），逐块搬上 GPU。

**ISC 的 `refine_mecp` 配 `refine='caspt2'`**（`tests/test_isc_workflow.py`，GPU 才跑）。

* 用平移后的 HF 面找 CASSCF(2,2) + FIC-CASPT2 的交叉点，体系是 CH₂ 的单重态/三重态。
* 结果：3 个点，CASPT2 能隙从 4574 cm⁻¹ 收敛到 6.8 cm⁻¹，终点离 HF MECP 0.203 bohr。
* 在终点上用 `caspt2_gpu` 手算两个态（三重态 ROHF 轨道上做 CASSCF(2,2)，单重态加 S² 约束），
  能量与流程给出的相差 6.1e-10 Eh，能隙同为 6.8 cm⁻¹。
* 没有 CASPT2 梯度，所以真正的 CASPT2 MECP 无法对照。

**DF 的 Fock 一律走 `GPUDF`。**

* 参考是 PySCF CPU 的 DF CASCI 时，原来调用它自己的 get_jk，也就是主机上的 DF J/K。Fe 卟啉 FIC-NEVPT2 的 10.8 s 里有 7.4 s 花在这里。
* 现在 3.3 s，E2 不变。同一个 `GPUDF` 也给右端项积分用。
* `casscf_gpu` 的参考本来就在 GPU 上，不受影响。

**与 ORCA CPU 的计时对照。**

设置：

* ORCA 6.1.1 跑在一个 Perlmutter CPU 节点上（2× EPYC 7763，128 核），`%pal nprocs` 取 128 或 32，`NoFrozenCore`，其余用 ORCA 默认值。
  * NoRI 是精确积分。
  * RI 是 CASSCF 用 RIJCOSX + def2/J，PT2 用 `TrafoStep RI`（def2-SVP/C）。
* 我们用同一组 ORCA CASSCF 轨道（`orca_2json` 导出），在一张 A100-80GB 上跑。
  * 导入后的 CASCI 能量与 ORCA 差 ≤ 3e-7。
  * DF 用 def2-universal-jkfit。
* 计时口径：
  * 我们的是第二次调用 `kernel()` 的墙钟时间，不含 JIT 编译。FIC-NEVPT2 一列是 FIC 和 SC 一起算的时间。
  * ORCA 的是输出里的 “CASPT2 time” / “NEVPT2 time”，不含 CASSCF。
* ORCA 的 PT2 在 CASSCF 不收敛时直接报错。为了让所有体系都能跑下去，CASSCF 判据放宽到 ETol 1e-5、GTol 3e-3。
* ORCA 的输入和输出在 `$PSCRATCH/mrpt2_timing/<体系>/`。

| 体系 | 基函数 | CAS | ORCA CASPT2：NoRI 128 核 / 32 核；RI 128 核 | 我们 CASPT2 | ORCA FIC-NEVPT2：NoRI / RI，128 核 | 我们 FIC+SC-NEVPT2 |
|---|---|---|---|---|---|---|
| p-benzyne | 104 | (10,10) | 300 s / 45 s；295 s | DF 1.6 s，精确 3.5 s | 21.9 s / 9.7 s | DF 1.5 s，精确 3.3 s |
| 二茂铁 | 221 | (10,10) | 736 s / 166 s；797 s | DF 3.3 s | 70.1 s / 13.1 s | DF 1.7 s |
| Mn(CO)₅Br | 203 | (6,6) | 514 s / 101 s；428 s | DF 2.2 s | 52.8 s / 7.4 s | DF 0.8 s |
| p-benzyne | 104 | (12,12) | — / 98 s；— | DF 4.2 s，精确 6.0 s | 66.9 s / 52.9 s | DF 6.8 s，精确 8.7 s |
| Fe 卟啉（五重态） | 427 | (6,5) | 2510 s / 789 s；2392 s（三次都是 50 次迭代未收敛） | DF 106 s | 242 s / 19.5 s | DF 3.3 s |

结论：

* **ORCA 的 CASPT2 在 128 核上反而慢。** 四个体系用 32 核都比 128 核快 3.2–6.7 倍，下面的加速比都按 ORCA 最快的那次算。
* **CASPT2 快 23–50 倍，Fe 卟啉只快 7 倍。** p-benzyne CAS(10,10) 28 倍（精确积分 13 倍），CAS(12,12) 23 倍（精确 16 倍），二茂铁 50 倍，Mn(CO)₅Br 46 倍。
  * Fe 卟啉：ORCA 迭代 50 次都没收敛就停了，残差 3e-4（NoRI）和 2e-3（RI）。
  * 我们的 PCG 收敛到相对 1e-9，用了 74 次迭代（106 s），对 ORCA 32 核是 7.4 倍。
  * `conv_tol=1e-6` 时 36 次迭代、约 55 s，是 14 倍（见 §8.8）。
* **FIC-NEVPT2 快 6–9 倍**（对 ORCA RI 128 核）。ORCA 的 FIC-NEVPT2 不用迭代，RI 版本身就很快。我们这一列还多算了 SC。
* **能量。**
  * 我们 DF 与 ORCA NoRI 差 2.8–3.4e-4（二茂铁、Mn；Fe 卟啉的 FIC-NEVPT2 和 CASPT2 都是 3.2e-4）。
  * ORCA RI 与 NoRI 的差：FIC-NEVPT2 是 6e-4–1.3e-3，CASPT2 是 8e-3（二茂铁）和 1.3e-2（Mn）。不过 ORCA 的 RI 跑法会用 RIJCOSX 重新优化 CASSCF，E0 也变了 2–9e-4。
  * p-benzyne CAS(10,10) 上我们 DF 与精确积分差 1.8e-5（CASPT2）、2.5e-5（NEVPT2）。
* **ORCA 在没收敛的 CASSCF 上和我们差得多。** 在上面的 GTol 3e-3 轨道上比精确积分：p-benzyne CAS(10,10) 的 CASPT2 差 1.0e-5，FIC-NEVPT2 差 4.2e-5；CAS(12,12) 分别差 5.1e-6 和 9.0e-6。
  * 把 D3TPre/D4TPre 设成 0 只改变 ORCA 1e-7。
  * 把 CASSCF 收紧到 GTol 1e-7、D3TPre = D4TPre = 0 后，CASPT2 差 7.8e-8，FIC-NEVPT2 差 2.6e-7，E0 差 3.1e-8。剩下的差别在 json 导出轨道的精度（正交性 6e-8）上。
  * 我们的公式不假定 Brillouin 条件，CASCI 参考的暴力对照一致到 1e-12。所以 ORCA 的 PT2 大概用到了 CASSCF 收敛的条件 `[?]`。
* Mn(CO)₅Br 原来用 CAS(8,8)，ORCA 的 CASSCF 在两个活性空间之间来回振荡（±7 mEh）。
  * 原因：MP2 自然轨道里，三个 t2g 轨道（占据 1.874–1.888）和三个配对轨道（0.125–0.136）两边都有明显的间隙，但第 4 对（1.931 / 0.059）和旁边的轨道（1.936 / 0.058）几乎简并。
  * 改用这 6 个轨道做 CAS(6,6)，从 MP2 自然轨道出发 138 s 就收敛了。

### 8.8 还没做

* G 类整块存（见 §8.7）。
* MS-MR 不支持 IPEA 移动和 XDW 权重。
* MS-CASPT2 / QD-NEVPT2 没接进 `isc` 流程：MECP 上的两个态自旋不同，各自用单态理论就够。
* CAS(14,14) 剩下的大头是 Dyall 串（113 s）：Y、Z 族没有转置对称。
* **PCG 的收敛判据偏紧。** 默认 `conv_tol` 是相对 |v| 的 1e-9。Fe 卟啉（见上表）要 74 次迭代，每次约 1.3 s，
  其中 H 类分 6 块。
  * 改成 1e-6 后只要 36 次，solve 从 103 s 降到 53 s，E2 只变 4.4e-8 Eh。
  * ORCA 在同一体系上也收敛得很慢：RI 版 50 次迭代后残差还在 2e-3，没收敛。
  * 报出的 E2 = v·x 对残差是线性的。换成 Hylleraas 泛函后误差变成二次的，可以放宽判据而不丢精度。
    但 MS/XMS 的非对角元仍是线性的。
