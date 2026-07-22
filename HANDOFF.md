# 松耦合 GNSS/INS EKF-MHE 项目交接文档

## 1. 文档目的

本文档面向后续继续维护松耦合仓库、复现实验，以及研究“分片线性神经网络替代 MHE 求解器”的开发者。内容以当前仓库实际执行路径为准，重点回答以下问题：

- 当前普通 EKF 和 MHE 主线到底运行什么机制；
- GNSS outage、GNSS 延迟输入、OOSM 和 ZUPT 实验已经完成到什么程度；
- 哪些配置和输出属于当前主线，哪些只是历史实验残留；
- 如何复现普通、outage 和 delay 对比实验；
- 如果用分片线性神经网络替代 MHE，应在哪里采集数据、输入输出如何定义、怎样避免破坏物理一致性；
- 当前仓库还存在哪些已知风险和清理任务。

本文档不是对旧 `README.md` 的转述。旧文档存在编码损坏和机制描述滞后的问题，判断算法机制时应以本文件和实际执行代码为准。

---

## 2. 当前结论摘要

### 2.1 已完成的主线

当前仓库已经形成一条可运行的松耦合 GNSS/INS 基线：

1. EKF 与 MHE 共用完整 INS 机械编排、21 维误差状态定义和 IMU 噪声模型。
2. EKF 在 GNSS 历元使用位置观测更新。
3. 当前 MHE 主线使用与参考线性滑窗机制对齐的正规方程求解，不使用手工定义的 `prior_scale`、`gnss_scale`、`dyn_scale`。
4. MHE 的先验、动力学和 GNSS 权重分别来自状态协方差、累计过程噪声协方差和 GNSS 文件标准差。
5. MHE 默认反馈并输出窗口末端节点，`output_node_lag=0`。
6. 已实现 GNSS outage：KF 跳过 GNSS 更新，MHE 逐节点删除 GNSS 因子而保留先验和动力学因子。
7. 已实现 GNSS 延迟输入：KF 支持 `naive` 和 `oosm`，MHE 支持将迟到观测插回历史窗口节点并重传播至窗口末端。
8. 已实现基于 IMU 滑窗静止检测的 ZUPT，可用于 KF 和 MHE，但默认关闭。
9. 已提供普通实验、outage、delay 的统一评价与绘图脚本，以及 outage duration 和 delay sweep 脚本。

### 2.2 当前普通长序列基线

以下指标由当前已有普通输出重新计算，真值文件为 `dataset/truth.nav`，不是历史日志中的手工摘录：

| 指标 | KF | MHE |
|---|---:|---:|
| 有效样本数 | 672398 | 672398 |
| 位置模长 RMSE | 0.015254 m | 0.015253 m |
| 位置模长 MAE | 0.013286 m | 0.013278 m |
| 北向位置 RMSE | 0.008892 m | 0.008882 m |
| 东向位置 RMSE | 0.008535 m | 0.008534 m |
| 垂向位置 RMSE | 0.008988 m | 0.008996 m |
| 速度模长 RMSE | 0.003586 m/s | 0.003594 m/s |
| 姿态模长 RMSE | 0.017868 deg | 0.018141 deg |

这组结果说明当前普通高质量 GNSS 场景下，MHE 与 KF 已处于基本一致的精度水平。该表只是当前输出快照，不是自动化回归测试；修改配置、数据或算法后必须重新运行并重新统计。

### 2.3 对后续神经网络工作的核心判断

当前主线 MHE 求解的是线性正规方程：

$$
\Lambda X = \eta.
$$

因此，如果神经网络只学习从同一组因子映射到当前精确求解器的输出，那么它本质上是近似求解器：

$$
\hat X_\theta \approx \Lambda^{-1}\eta.
$$

它可以研究推理速度、固定计算量和硬件部署，但原则上不会自然比教师求解器更准确。若目标是提高估计精度，需要改变的不只是求解器，还可能包括噪声自适应、异常观测处理、动力学模型或损失函数。

后续实验必须同时保留三条对照：

1. 当前稠密精确线性求解器；
2. 稀疏或块三对角直接求解器；
3. 分片线性神经网络近似求解器。

---

## 3. 仓库位置与版本状态

### 3.1 仓库根目录

```text
C:\Master\MHE\MHE_GINS_py\esMHE
```

所有命令建议先进入该目录：

```powershell
cd C:\Master\MHE\MHE_GINS_py\esMHE
```

### 3.2 Git 状态

当前仓库信息：

- 分支：`main`
- 当前提交：`04fbb38 Initial LC MHE baseline`
- 标签：`lc-delay-oosm-complete`
- 远程仓库：`git@github.com:daxuansu/esMHE_LC.git`

当前工作区并非干净状态：

```text
M  dataset/kf-gins.yaml
?? scripts/evaluate_normal_compare.py
?? scripts/plot_outage_duration_compare.py
?? scripts/sweep_gnss_delay.py
?? scripts/sweep_gnss_outage_duration.py
```

后续提交前应先确认这些文件是否全部属于预期实验成果，不要通过 `git reset --hard` 或覆盖文件的方式清理工作区。

### 3.3 目录重解析点说明

当前根目录下的 `config/`、`dataset/`、`scripts/`、`src/` 等部分路径采用 Windows 重解析点。运行和文档引用统一以仓库根目录下的以下路径为准：

```text
src/
scripts/
dataset/
config/
```

不要从嵌套的历史 `MHE_GINS_py/esMHE/temp/` 路径推断主程序入口。

---

## 4. 目录结构与职责

```text
esMHE/
├─ HANDOFF.md
├─ README.md
├─ equation.md
├─ requirements.txt
├─ config/
│  └─ kf-gins.yaml
├─ dataset/
│  ├─ kf-gins.yaml
│  ├─ Leador-A15.txt
│  ├─ GNSS-RTK.txt
│  ├─ truth.nav
│  ├─ KF/
│  └─ MHE/
├─ scripts/
│  ├─ evaluate_normal_compare.py
│  ├─ evaluate_outage_compare.py
│  ├─ evaluate_delay_compare.py
│  ├─ plot_navresult.py
│  ├─ plot_mhe_kf_compare.py
│  ├─ sweep_gnss_outage_duration.py
│  ├─ plot_outage_duration_compare.py
│  └─ sweep_gnss_delay.py
└─ src/
   ├─ kf_gins.py
   ├─ common/
   ├─ fileio/
   └─ kfgins/
      ├─ gi_engine.py
      ├─ insmech.py
      ├─ mhe_engine.py
      ├─ gnss_outage.py
      └─ kf_gins_types.py
```

关键职责：

| 文件 | 职责 |
|---|---|
| `src/kf_gins.py` | 配置读取、数据调度、outage/delay/OOSM 调度、输出和终端统计 |
| `src/kfgins/gi_engine.py` | INS 传播、误差状态传播、EKF 更新、MHE 接口、ZUPT、反馈 |
| `src/kfgins/insmech.py` | 完整惯导机械编排 |
| `src/kfgins/mhe_engine.py` | 当前线性滑窗 MHE 和保留的历史非线性实验代码 |
| `src/kfgins/gnss_outage.py` | outage mask 和独立评价函数 |
| `dataset/kf-gins.yaml` | 当前主配置 |
| `scripts/evaluate_normal_compare.py` | 普通 KF/MHE 误差统计与绘图 |
| `scripts/evaluate_outage_compare.py` | outage 逐段评价和阴影图 |
| `scripts/evaluate_delay_compare.py` | delay 多方法统计与绘图 |

---

## 5. 环境与数据格式

### 5.1 Python 环境

`requirements.txt` 对应的主要环境为：

- Python 3.10
- NumPy 2.2.5
- SciPy 1.15.3
- Matplotlib 3.10.0
- PyYAML 6.0.2

创建环境：

```powershell
conda create --name kf-gins-env --file .\requirements.txt
conda activate kf-gins-env
```

### 5.2 当前数据

| 文件 | 作用 |
|---|---|
| `dataset/Leador-A15.txt` | 200 Hz IMU 增量数据，读取前 7 列 |
| `dataset/GNSS-RTK.txt` | GNSS 位置与逐历元标准差 |
| `dataset/truth.nav` | 位置、速度、姿态评价真值 |

主配置处理区间：

```yaml
starttime: 456300
endtime: -1
```

`endtime: -1` 表示处理至数据末尾。

### 5.3 坐标系和单位

- 名义位置：大地坐标 BLH，纬度和经度在内部使用 rad，高程使用 m；
- 名义速度：当地 NED，单位 m/s；
- 名义姿态：机体系到导航系，配置输入为 roll/pitch/yaw，单位 deg，内部使用 rad；
- IMU 机体系：前、右、下，即 FRD；
- GNSS 杆臂：FRD，单位 m；
- 位置误差状态：当地 NED，单位 m；
- 姿态误差状态：小角度，单位 rad；
- 陀螺零偏配置：deg/h；
- 加速度计零偏配置：mGal；
- 比例因子配置：ppm。

当前杆臂为：

```yaml
antlever: [0.136, -0.301, -0.184]
```

---

## 6. 统一状态定义

EKF 和当前 MHE 共用 21 维误差状态：

$$
\delta x =
\begin{bmatrix}
\delta p^n &
\delta v^n &
\delta \phi^n &
\delta b_g^b &
\delta b_a^b &
\delta s_g &
\delta s_a
\end{bmatrix}^{\mathsf T}.
$$

各分量索引为：

| 索引 | 状态 |
|---|---|
| `0:3` | NED 位置误差 $\delta p^n$ |
| `3:6` | NED 速度误差 $\delta v^n$ |
| `6:9` | 姿态小角误差 $\delta\phi^n$ |
| `9:12` | 陀螺零偏误差 $\delta b_g^b$ |
| `12:15` | 加速度计零偏误差 $\delta b_a^b$ |
| `15:18` | 陀螺比例因子误差 $\delta s_g$ |
| `18:21` | 加速度计比例因子误差 $\delta s_a$ |

连续噪声维数为 18，包含：

$$
w =
\begin{bmatrix}
w_{\mathrm{ARW}} &
w_{\mathrm{VRW}} &
w_{b_g} &
w_{b_a} &
w_{s_g} &
w_{s_a}
\end{bmatrix}^{\mathsf T}.
$$

IMU 零偏和比例因子采用一阶 Gauss-Markov 模型，相关时间由 YAML 中的 `corrtime` 决定。

---

## 7. INS 与误差状态传播

### 7.1 名义状态传播

每个 IMU 小步先补偿零偏和比例因子：

$$
\Delta\tilde\theta_k
=
\frac{\Delta\theta_k-b_{g,k}\Delta t_k}{1+s_{g,k}},
$$

$$
\Delta\tilde v_k
=
\frac{\Delta v_k-b_{a,k}\Delta t_k}{1+s_{a,k}}.
$$

补偿后的 IMU 增量进入完整 INS 机械编排，更新位置、速度和姿态。机械编排中包含地球曲率、重力、地球自转和运输角速度等项。

### 7.2 误差状态传播

连续误差模型为：

$$
\dot{\delta x}=F\delta x+Gw.
$$

当前实现使用一阶离散化：

$$
\Phi_k \approx I+F_k\Delta t_k.
$$

离散过程噪声为：

$$
Q_{d,k}^{(0)}=G_kQ_cG_k^{\mathsf T}\Delta t_k,
$$

$$
Q_{d,k}
=
\frac{1}{2}
\left(
\Phi_kQ_{d,k}^{(0)}\Phi_k^{\mathsf T}
+Q_{d,k}^{(0)}
\right).
$$

EKF 每个 IMU 小步传播：

$$
\delta x_{k+1}^{-}=\Phi_k\delta x_k^{+},
$$

$$
P_{k+1}^{-}
=
\Phi_kP_k^{+}\Phi_k^{\mathsf T}+Q_{d,k}.
$$

### 7.3 GNSS 节点间累计量

MHE 不为每个 IMU 小步建立独立节点，而是将两个 GNSS 节点之间的 IMU 传播压缩为一个过程因子：

$$
\Phi_{\mathrm{acc}}
\leftarrow
\Phi_k\Phi_{\mathrm{acc}},
$$

$$
Q_{\mathrm{acc}}
\leftarrow
\Phi_kQ_{\mathrm{acc}}\Phi_k^{\mathsf T}+Q_{d,k}.
$$

到达 GNSS 节点后，当前 `\Phi_{\mathrm{acc}}` 和 `Q_{\mathrm{acc}}` 写入滑窗过程因子，然后重置：

$$
\Phi_{\mathrm{acc}}\leftarrow I,
\qquad
Q_{\mathrm{acc}}\leftarrow 0.
$$

因此，MHE 动力学权重不是固定手调值，而是由该段真实 IMU 时长、姿态、运动状态和 IMU 噪声共同决定。

---

## 8. EKF 更新机制

### 8.1 GNSS 天线位置

由 IMU 中心位置和杆臂得到天线相位中心：

$$
p_{\mathrm{ant}}^{\mathrm{BLH}}
=
p_{\mathrm{imu}}^{\mathrm{BLH}}
+D_R^{-1}(p)C_b^n l^b.
$$

### 8.2 位置观测残差

当前残差采用“预测减观测”的局部 NED 表达：

$$
z_k
=
D_R(p_k)
\left(
p_{\mathrm{ant},k}^{\mathrm{BLH}}
-p_{\mathrm{GNSS},k}^{\mathrm{BLH}}
\right).
$$

观测矩阵包含位置和姿态杆臂项：

$$
H_k
=
\begin{bmatrix}
I_3 & 0 & [C_b^nl^b]_{\times} & 0
\end{bmatrix}.
$$

GNSS 观测噪声直接来自文件中每个历元的三轴标准差：

$$
R_k
=
\operatorname{diag}
\left(
\sigma_{N,k}^2,
\sigma_{E,k}^2,
\sigma_{D,k}^2
\right).
$$

### 8.3 EKF 更新与反馈

$$
K_k=P_k^-H_k^{\mathsf T}
\left(H_kP_k^-H_k^{\mathsf T}+R_k\right)^{-1},
$$

$$
\delta x_k^+
=
\delta x_k^-+K_k
\left(z_k-H_k\delta x_k^-\right).
$$

协方差使用 Joseph 形式更新：

$$
P_k^+
=
(I-K_kH_k)P_k^-(I-K_kH_k)^{\mathsf T}
+K_kR_kK_k^{\mathsf T}.
$$

随后将误差状态反馈到名义位置、速度、姿态、零偏和比例因子，并将误差状态清零。

---

## 9. 当前 MHE 主线机制

### 9.1 必须区分的两条代码路径

`src/kfgins/mhe_engine.py` 同时保留了两套实现：

1. 当前主线：`add_gnss_factor_cpp()` 和 `_solve_cpp_linear_window()`；
2. 历史实验路径：`add_measurement()`、SciPy `least_squares`、有限差分/解析 Jacobian 验证、旧 arrival-cost 统计等。

当前 `GIEngine.mheUpdate()` 只调用第一条线性滑窗路径。后续分析和网络替代不得把历史 `add_measurement()` 路径误认为当前运行机制。

### 9.2 滑窗变量

窗口中有 $N$ 个 GNSS 时间节点，每个节点优化一个 21 维误差状态：

$$
X=
\begin{bmatrix}
\delta x_0^{\mathsf T} &
\delta x_1^{\mathsf T} &
\cdots &
\delta x_{N-1}^{\mathsf T}
\end{bmatrix}^{\mathsf T}.
$$

默认窗口长度为：

```yaml
mhe:
  window_size: 10
```

满窗时变量维数为：

$$
n_X=21N=210.
$$

### 9.3 先验因子

窗口首节点先验残差为：

$$
r_{\mathrm{prior}}
=
\delta x_0-\mu_0.
$$

代价为：

$$
J_{\mathrm{prior}}
=
r_{\mathrm{prior}}^{\mathsf T}
P_0^{-1}
r_{\mathrm{prior}}.
$$

其中 $P_0$ 来自该节点保存的状态协方差，不再使用手工 `prior_scale`。

需要准确理解当前边界信息机制：

- 当前线性主线没有在 `_solve_cpp_linear_window()` 内显式执行一次 Schur 补矩阵消元；
- 求解后从完整正规矩阵逆中提取窗口末端协方差，并反馈给 `GIEngine.Cov_`；
- 新节点进入窗口时会携带当时的协方差；
- 求解结果通过 rebase 更新窗口内先验均值和残差，避免重复施加同一修正。

因此它属于“传播并携带等效协方差信息的滑窗先验”，不能在论文或代码说明中误写成当前函数每次都显式计算 Schur 补。历史非线性路径中保留了显式 arrival/Schur 相关代码，但当前主线没有调用它。

### 9.4 动力学因子

相邻节点过程残差写成：

$$
r_{\mathrm{dyn},i}
=
\delta x_{i+1}
-\Phi_{\mathrm{acc},i}\delta x_i
+r_i.
$$

首次建立因子时 $r_i=0$。求解并 rebase 后，代码更新 $r_i$，使已有因子相对于新的线性化基准保持一致。

动力学代价为：

$$
J_{\mathrm{dyn}}
=
\sum_{i=0}^{N-2}
r_{\mathrm{dyn},i}^{\mathsf T}
Q_{\mathrm{acc},i}^{-1}
r_{\mathrm{dyn},i}.
$$

这意味着：

- IMU 传播可靠时，$Q_{\mathrm{acc},i}$ 较小，动力学约束更强；
- 间隔变长或过程噪声增大时，$Q_{\mathrm{acc},i}$ 增大，动力学约束自动放松；
- 该权重随 GNSS 节点间实际传播过程变化，不是固定标量。

### 9.5 GNSS 因子

每个可用 GNSS 节点的线性观测残差为：

$$
r_{\mathrm{GNSS},i}
=
H_i\delta x_i-z_i.
$$

代价为：

$$
J_{\mathrm{GNSS}}
=
\sum_{i\in\mathcal A}
r_{\mathrm{GNSS},i}^{\mathsf T}
R_i^{-1}
r_{\mathrm{GNSS},i},
$$

其中 $\mathcal A$ 是当前窗口内 GNSS 可用节点集合，$R_i$ 由 GNSS 文件标准差构造。

outage 节点不设置超大 $R_i$，而是完全不添加该 GNSS 残差。

### 9.6 可选 ZUPT 因子

检测到静止时，零速观测为：

$$
z_{\mathrm{zupt}}=v^n.
$$

其观测矩阵只选择速度误差状态：

$$
H_{\mathrm{zupt}}
=
\begin{bmatrix}
0&I_3&0
\end{bmatrix}.
$$

噪声为：

$$
R_{\mathrm{zupt}}
=
\operatorname{diag}
\left(
\sigma_{v_N}^2,
\sigma_{v_E}^2,
\sigma_{v_D}^2
\right).
$$

当同一节点同时有 GNSS 和 ZUPT 时，两类观测按块对角方式合并。

### 9.7 总优化问题

当前窗口目标为：

$$
X^\star
=
\arg\min_X
\left(
J_{\mathrm{prior}}
+J_{\mathrm{dyn}}
+J_{\mathrm{GNSS}}
+J_{\mathrm{zupt}}
\right).
$$

所有因子已经是线性的，因此目标可以写成：

$$
J(X)
=
\frac{1}{2}X^{\mathsf T}\Lambda X
-X^{\mathsf T}\eta
+c.
$$

求解器直接计算：

$$
\Lambda X^\star=\eta.
$$

默认使用：

```python
np.linalg.solve(normal, rhs)
```

若矩阵求解失败，则回退到：

```python
np.linalg.lstsq(...)
np.linalg.pinv(...)
```

同时计算完整正规矩阵逆，并提取末节点协方差块：

$$
P_{N-1}
=
\left[\Lambda^{-1}\right]_{N-1,N-1}.
$$

### 9.8 正规矩阵块结构

动力学因子 $r_i=\delta x_{i+1}-\Phi_i\delta x_i$ 对正规矩阵的贡献为：

$$
\Delta\Lambda_{i,i}
=
\Phi_i^{\mathsf T}Q_i^{-1}\Phi_i,
$$

$$
\Delta\Lambda_{i,i+1}
=
-\Phi_i^{\mathsf T}Q_i^{-1},
$$

$$
\Delta\Lambda_{i+1,i}
=
-Q_i^{-1}\Phi_i,
$$

$$
\Delta\Lambda_{i+1,i+1}
=
Q_i^{-1}.
$$

GNSS 或 ZUPT 因子的贡献为：

$$
\Delta\Lambda_{i,i}
=
H_i^{\mathsf T}R_i^{-1}H_i,
$$

$$
\Delta\eta_i
=
H_i^{\mathsf T}R_i^{-1}z_i.
$$

因此 $\Lambda$ 具有天然的块带状结构。当前实现仍构造稠密矩阵，没有利用块三对角结构，这是后续优化速度时应优先建立的非神经网络基线。

### 9.9 求解后 rebase 与闭环反馈

求解后对窗口中已有因子进行 rebase：

$$
\mu_i\leftarrow\mu_i-\delta x_i^\star,
$$

$$
z_i\leftarrow z_i-H_i\delta x_i^\star,
$$

$$
r_i\leftarrow
r_i+delta x_i^\star-\Phi_i\delta x_{i-1}^\star.
$$

窗口末端修正反馈到当前在线名义状态，反馈内容包括：

- 位置；
- 速度；
- 姿态；
- 陀螺零偏；
- 加速度计零偏；
- 陀螺比例因子；
- 加速度计比例因子。

若 MHE 求解失败且当前节点存在 GNSS，当前代码会回退到一次 EKF GNSS 更新。后续做求解器成功率统计时必须单独记录该回退，否则结果文件看起来连续并不等于每个窗口都由 MHE 成功求解。

---

## 10. GNSS Outage 实验

### 10.1 mask 定义

`build_gnss_outage_mask()` 只生成布尔 mask，不修改原始 GNSS 数据：

- `True`：GNSS 可用；
- `False`：GNSS 观测不存在。

每个 outage 区间为：

$$
[t_{\mathrm{start}},t_{\mathrm{end}}).
$$

第一段起点为：

$$
t_{\mathrm{start},0}
=
t_{\mathrm{process\ start}}
+t_{\mathrm{init}}
+t_{\mathrm{offset}}.
$$

后续每隔 `interval` 生成一段。若：

$$
t_{\mathrm{end}}+t_{\mathrm{recover\ margin}}>t_{\mathrm{data\ end}},
$$

则丢弃该 outage，保证保留恢复区间。

当前基准配置：

```yaml
gnss_outage:
  enable: false
  init_time: 360.0
  outage_duration: 60.0
  interval: 180.0
  offset: 0.0
  recover_margin: 30.0
```

`init_time` 相对于 `starttime`，不是相对于 GNSS 文件第一条记录。

### 10.2 KF 行为

outage 内：

```text
GNSS update = skipped
INS propagation = retained
```

没有 last GNSS、插值、前向填充、nearest 或“大标准差伪装 outage”。

### 10.3 MHE 行为

MHE 对窗口内每个节点单独判断 `available`：

- 可用节点添加 GNSS 因子；
- outage 节点不添加 GNSS 因子；
- 先验和动力学因子始终保留；
- 可选 ZUPT 因子不因 outage 自动关闭；
- 当前窗口末端处于 outage，不会删除窗口中更早的可用 GNSS 因子。

这保证 MHE 只使用当前时刻及历史观测，不使用未来 GNSS。

### 10.4 outage 评价

评价函数独立于滤波主循环，估计结果直接与 `truth.nav` 比较，而不是与完整 KF 比较。

定义：

$$
e=p_{\mathrm{est}}-p_{\mathrm{ref}},
$$

$$
e_H=\sqrt{e_N^2+e_E^2},
$$

$$
e_V=|e_D|,
$$

$$
e_{3D}=\sqrt{e_N^2+e_E^2+e_D^2}.
$$

逐段指标包括：

- horizontal max error；
- vertical max error；
- 3D max error；
- outage end horizontal error；
- recovery jump；
- 各 outage 最大误差的 RMS。

`outage_end_horizontal_error` 使用严格位于 outage 区间内的最后一个有效估计样本，不使用恢复后的 GNSS 样本。

### 10.5 已完成的 duration sweep

脚本默认扫描：

```text
1 s, 2 s, 5 s, 10 s, 30 s, 60 s
```

默认 MHE 窗口长度固定为 10，用于覆盖失效时长短于、接近和长于窗口跨度的情形。

---

## 11. GNSS 延迟输入与 OOSM

### 11.1 延迟定义

`delay_steps` 表示延迟 $N$ 个 GNSS 历元，不是延迟 $N$ 个 IMU 样本。代码根据 GNSS 时间戳中位间隔计算实际延迟秒数：

$$
t_{\mathrm{delay}}
=
N_{\mathrm{GNSS}}\operatorname{median}(\Delta t_{\mathrm{GNSS}}).
$$

### 11.2 KF naive

迟到 GNSS 到达后，直接在当前最新状态上使用该历史观测内容：

$$
z(t_k)\quad\text{at}\quad t_k+t_{\mathrm{delay}}.
$$

这是故意保留时间错配的基线，用于展示普通 KF 面对迟到观测时的性能退化。

### 11.3 KF OOSM

OOSM 机制：

1. 缓存历史状态、协方差和对应时间；
2. 缓存足够覆盖延迟区间的 IMU；
3. 迟到 GNSS 到达时匹配原始测量时刻的历史节点；
4. 在历史节点执行 GNSS 更新；
5. 用缓存 IMU 从历史节点重新传播至当前时刻；
6. 将重放后的状态和协方差替换当前在线状态。

终端会统计匹配、丢失、历史更新、重放成功/失败、平均重放 IMU 步数和节点延迟。

### 11.4 MHE 延迟观测

MHE 的处理方式为：

1. 在观测原始时刻创建 placeholder 节点；
2. placeholder 的 `available=False`，因此不添加 GNSS 因子；
3. 迟到观测到达时，在当前窗口内查找原始时间对应节点；
4. 将 GNSS 因子插入该历史节点；
5. 重新求解当前窗口；
6. 从被修正的历史节点使用保存的 IMU 段重传播到窗口末端；
7. 用新的末端状态更新在线名义轨迹。

若原始测量节点已经滑出窗口，则该迟到 GNSS 被明确丢弃并计数，不会伪装成当前观测。

### 11.5 已删除的机制

KF delay 的 `drop` 模式已经删除。当前有效模式只有：

```text
naive
oosm
```

---

## 12. ZUPT 机制

### 12.1 静止检测

ZUPT 在启用时对全序列生效，不只在 outage 段生效。检测器使用 IMU 滑窗统计：

- 陀螺均值模长；
- 陀螺各轴标准差；
- 加速度模长标准差；
- 加速度模长均值与当地重力的差值。

当前配置：

```yaml
zupt:
  enable: false
  window_size: 100
  min_interval: 1.0
  gyro_mean_threshold: 0.006
  gyro_std_threshold: 0.004
  acc_norm_std_threshold: 0.08
  acc_norm_mean_threshold: 0.03
  vel_std: [0.10, 0.10, 0.10]
```

### 12.2 参数含义

- `window_size`：参与静止判定的连续 IMU 样本数；
- `min_interval`：两次 ZUPT 更新的最小时间间隔，避免连续高度相关约束被重复注入；
- 四个 threshold：静止判定门限；
- `vel_std`：零速观测标准差，不是静止检测门限。

### 12.3 当前经验结论

已有实验表明：

- 门限过严时几乎不触发，结果接近未启用 ZUPT；
- 门限过松时会在运动段误触发，个别 outage 段误差明显恶化；
- ZUPT 是否有效取决于真实静止片段和检测器精确率，不能默认认为启用后一定改善。

因此当前普通基线默认 `enable: false`。

---

## 13. 配置项的实际有效性

当前 YAML 的 MHE 段为：

```yaml
mhe:
  window_size: 10
  max_nfev: 80
  dyn_residual_mode: "linear"
```

实际主线中的有效性：

| 配置 | 当前线性主线是否生效 | 说明 |
|---|---|---|
| `window_size` | 是 | 决定线性滑窗节点数 |
| `max_nfev` | 否 | 仅供历史 SciPy 非线性路径使用 |
| `dyn_residual_mode` | 否 | 仅供历史非线性/FD 验证路径使用 |

同理，早期实验中使用过的 `prior_scale`、`gnss_scale`、`dyn_scale` 和各轴手工缩放已经不属于当前主线权重机制。

后续清理配置时，可以在确认不再需要历史非线性路径后删除无效项；在此之前不要误以为增大 `max_nfev` 会改变当前 MHE 结果。

---

## 14. 输出文件规则

### 14.1 输出目录

主程序按照 `mode` 分目录：

```text
dataset/KF/
dataset/MHE/
```

实际根目录由 YAML 的 `outputpath` 决定。

### 14.2 普通实验

```text
KF/KF_GINS_Navresult.nav
KF/KF_GINS_IMU_ERR.txt
MHE/KF_GINS_Navresult.nav
MHE/KF_GINS_IMU_ERR.txt
MHE/MHE_NumGnssFactors.txt
```

虽然 MHE 的主轨迹文件仍沿用 `KF_GINS_Navresult` 文件名，但应通过父目录 `MHE/` 区分方法。

### 14.3 Delay 实验

```text
KF/KF_GINS_Navresult_delay_naive.nav
KF/KF_GINS_Navresult_delay_oosm.nav
MHE/KF_GINS_Navresult_delay.nav
```

对应的 IMU 误差文件使用相同后缀。

### 14.4 Outage 和 ZUPT 后缀

启用实验后，文件名按顺序组合后缀：

```text
_outage
_zupt
_delay_naive
_delay_oosm
_delay
```

如果同时启用多个实验，后缀会组合。正式对照实验建议一次只启用一个主要变量，避免结果命名和归因混乱。

### 14.5 非权威辅助文件

当前已有的 `MHE_OptimizedEndState*.nav` 为空文件。当前线性主线的权威轨迹输出是：

```text
MHE/KF_GINS_Navresult*.nav
```

不要把空的 `MHE_OptimizedEndState*.nav` 用作评价输入。该辅助输出接口属于历史输出链，后续可以清理。

---

## 15. 可复现实验命令

以下命令均从仓库根目录执行。

### 15.1 普通 KF

确认配置：

```yaml
mode: "KF"
gnss_outage:
  enable: false
gnss_delay:
  enable: false
zupt:
  enable: false
```

运行：

```powershell
python .\src\kf_gins.py --conf .\dataset\kf-gins.yaml
```

### 15.2 普通 MHE

只将：

```yaml
mode: "MHE"
```

再运行同一命令：

```powershell
python .\src\kf_gins.py --conf .\dataset\kf-gins.yaml
```

### 15.3 普通结果对比

```powershell
python .\scripts\evaluate_normal_compare.py `
  --method "KF=.\dataset\KF\KF_GINS_Navresult.nav" `
  --method "MHE=.\dataset\MHE\KF_GINS_Navresult.nav" `
  --truth .\dataset\truth.nav `
  --outdir .\temp\normal_compare
```

输出包括：

- `normal_summary.csv`；
- 位置/速度/姿态模长误差图；
- NED 三轴位置和速度误差图；
- RPY 姿态误差图；
- 水平真实轨迹与估计轨迹；
- 真值与估计高度曲线。

### 15.4 Outage 单次实验

设置：

```yaml
gnss_outage:
  enable: true
gnss_delay:
  enable: false
```

分别用 `mode: "KF"` 和 `mode: "MHE"` 运行主程序，然后评价：

```powershell
python .\scripts\evaluate_outage_compare.py `
  --conf .\dataset\kf-gins.yaml `
  --kf-nav .\dataset\KF\KF_GINS_Navresult_outage.nav `
  --mhe-nav .\dataset\MHE\KF_GINS_Navresult_outage.nav `
  --truth .\dataset\truth.nav `
  --gnss .\dataset\GNSS-RTK.txt `
  --outdir .\temp\outage_compare
```

当前评价脚本实际会写：

- `outage_summary.csv`；
- `outage_summary.md`；
- `outage_eval_config.txt`；
- `outage_performance.png`。

若后续只需要 CSV，可以删除 Markdown 写出逻辑，但当前代码仍保留该输出。

### 15.5 Outage duration sweep

```powershell
python .\scripts\sweep_gnss_outage_duration.py `
  --base-conf .\dataset\kf-gins.yaml `
  --durations 1 2 5 10 30 60 `
  --window-size 10 `
  --outdir .\temp\outage_duration_sweep
```

只对已有结果重新统计：

```powershell
python .\scripts\sweep_gnss_outage_duration.py `
  --base-conf .\dataset\kf-gins.yaml `
  --durations 1 2 5 10 30 60 `
  --window-size 10 `
  --outdir .\temp\outage_duration_sweep `
  --skip-run
```

绘制指定持续时间的 KF/MHE 水平和 3D 误差对比：

```powershell
python .\scripts\plot_outage_duration_compare.py `
  --summary .\temp\outage_duration_sweep\outage_duration_sweep_summary.csv `
  --truth .\dataset\truth.nav `
  --durations 5 30 `
  --outdir .\temp\outage_duration_sweep\plots
```

### 15.6 Delay 单次实验

设置：

```yaml
gnss_delay:
  enable: true
  delay_steps: 3
```

KF naive：

```yaml
mode: "KF"
gnss_delay:
  enable: true
  delay_steps: 3
  kf_mode: "naive"
```

KF OOSM：

```yaml
mode: "KF"
gnss_delay:
  enable: true
  delay_steps: 3
  kf_mode: "oosm"
```

MHE：

```yaml
mode: "MHE"
gnss_delay:
  enable: true
  delay_steps: 3
```

三次均使用：

```powershell
python .\src\kf_gins.py --conf .\dataset\kf-gins.yaml
```

评价：

```powershell
python .\scripts\evaluate_delay_compare.py `
  --method "KF-naive=.\dataset\KF\KF_GINS_Navresult_delay_naive.nav" `
  --method "KF-OOSM=.\dataset\KF\KF_GINS_Navresult_delay_oosm.nav" `
  --method "MHE-delay=.\dataset\MHE\KF_GINS_Navresult_delay.nav" `
  --truth .\dataset\truth.nav `
  --outdir .\temp\delay_compare
```

### 15.7 Delay sweep

```powershell
python .\scripts\sweep_gnss_delay.py `
  --base-conf .\dataset\kf-gins.yaml `
  --delays 1 2 3 4 5 `
  --methods KF_naive KF_oosm MHE `
  --window-size 10 `
  --outdir .\temp\gnss_delay_sweep
```

---

## 16. 评价输出的解释原则

### 16.1 所有导航误差对真值计算

普通、outage 和 delay 的位置、速度、姿态误差都应与 `truth.nav` 对齐计算。KF 与 MHE 的互相对比只是展示方法差异，不能把完整 KF 当作真值。

### 16.2 时间对齐

评价脚本在估计轨迹和真值的重叠时间范围内计算，并将真值插值到估计时间戳。outage 评价还会使用区间边界保护，避免把恢复后的样本误计为 outage end。

### 16.3 主输出节点

当前 MHE 统一输出窗口末端节点。不要把历史 lag 输出与当前时间输出混合统计。

### 16.4 终端指标和 CSV

主程序默认会在结束时打印导航和 IMU 误差统计。设置：

```powershell
$env:MHE_METRICS='0'
```

可以关闭主程序末尾指标计算，但正式报告建议使用独立评价脚本生成 CSV，避免把评价逻辑耦合进滤波主循环。

---

## 17. 已知问题与技术债

### 17.1 无自动化测试

仓库当前没有 `tests/`、pytest 或 unittest 回归测试。普通运行成功不等于 outage、delay、OOSM 和 ZUPT 分支均未退化。

最低限度应增加：

1. outage mask 边界测试；
2. outage end 取样测试；
3. MHE 窗口中逐节点 GNSS availability 测试；
4. delay 时间戳和窗口匹配测试；
5. OOSM 历史更新与 IMU replay 测试；
6. 正规矩阵对称性和正定性测试；
7. 线性求解与块稀疏求解一致性测试。

### 17.2 当前求解器未利用稀疏结构

满窗正规矩阵为 $210\times210$，当前每个 GNSS 历元：

- 构造稠密 $\Lambda$；
- 求解 $\Lambda X=\eta$；
- 再求解 $\Lambda^{-1}$ 以获得完整协方差。

理论复杂度近似为：

$$
\mathcal O((21N)^3).
$$

但因子图结构实际上是块带状的。网络替代之前，应先建立只求末端协方差块的块消元或稀疏 Cholesky 基线。

### 17.3 MHE 失败会被 EKF 回退掩盖

只查看轨迹是否连续不能判断 MHE 是否每窗成功。当前需要补充：

- MHE solve success count；
- fallback count；
- `solve`、`lstsq`、`pinv` 分支计数；
- 正规矩阵条件数或最小特征值；
- 非有限解和超限修正计数。

### 17.4 历史代码仍在同一文件

旧 SciPy 非线性 MHE、有限差分 Jacobian、旧 cost 打印和 arrival 实验代码仍与主线共存。它们会增加阅读负担，并可能导致错误修改。

在删除前应先建立当前线性主线回归测试；删除时不要误删延迟 GNSS 重插和重传播所需的节点状态、IMU segment 接口。

### 17.5 编码问题

部分 Python 注释和旧 `README.md` 已出现乱码。YAML 当前中文注释是可读的，后续修改 YAML 必须使用 UTF-8 或 `utf-8-sig` 兼容方式，不要用默认 PowerShell 编码整文件重写。

### 17.6 配置存在失效项

`max_nfev` 和 `dyn_residual_mode` 对当前线性主线无效。保留它们容易让参数扫描产生错误结论。

### 17.7 辅助输出接口不一致

`MHE_OptimizedEndState*.nav` 当前为空，而主轨迹正常写入 `KF_GINS_Navresult*.nav`。后续应统一输出命名并删除无效辅助文件。

### 17.8 ZUPT 误触发风险

静止检测门限与 IMU 类型、采样率、安装振动和车辆工况相关。当前参数不能直接迁移到其他数据集。

---

## 18. 分片线性神经网络替代 MHE 的建议

### 18.1 明确替代边界

推荐只替代：

```text
_solve_cpp_linear_window()
```

保留以下物理链路不变：

- IMU 补偿；
- INS 机械编排；
- $F$、$G$、$\Phi$、$Q_d$ 计算；
- $\Phi_{\mathrm{acc}}$、$Q_{\mathrm{acc}}$ 累计；
- GNSS 残差、Jacobian 和 $R$；
- outage/delay availability 调度；
- OOSM 或 MHE 历史节点管理；
- 误差反馈和名义轨迹重传播。

这样才能把研究问题限定为“神经网络是否可以替代窗口线性求解器”，而不是把整个导航系统同时改写。

### 18.2 两种输入表示

#### 方案 A：直接输入正规方程

$$
u=
\left[
\operatorname{vec}(\Lambda),
\eta
\right].
$$

优点：

- 对当前线性求解问题信息充分；
- 不需要网络重新学习因子装配；
- 与状态和观测物理链解耦。

缺点：

- $210\times210$ 稠密输入较大；
- 大量严格为零或对称重复元素浪费维度；
- 数值尺度跨度大。

建议只输入对称上三角和已知非零块。

#### 方案 B：输入因子块

每个窗口样本保存：

$$
\mathcal F=
\left{
P_0,\mu_0,
\Phi_i,Q_i,r_i,
H_i,R_i,z_i,
m_i^{\mathrm{GNSS}},
m_i^{\mathrm{ZUPT}}
\right}.
$$

其中 $m_i$ 是 availability mask。

优点：

- 保留物理结构；
- 易于使用共享节点/边编码器；
- 更适合变化窗口和缺失观测。

缺点：

- 网络必须学习因子组合关系；
- 更难保证与精确正规方程等价。

第一版建议采用方案 A 建立可验证基线，再尝试方案 B。

### 18.3 输出定义

#### 完整窗口输出

$$
\hat X
=
\begin{bmatrix}
\widehat{\delta x}_0^{\mathsf T}&\cdots&
\widehat{\delta x}_{N-1}^{\mathsf T}
\end{bmatrix}^{\mathsf T}.
$$

这是最接近当前求解器的 drop-in replacement，因为 rebase 和 delay 历史节点重传播需要窗口内各节点解。

#### 仅末端输出

$$
\widehat{\delta x}_{N-1}.
$$

它适合低延迟在线输出，但不能无损支持：

- 全窗口 rebase；
- 历史节点迟到 GNSS 插入；
- 从历史节点重传播；
- 完整窗口诊断。

因此 delay 实验主线不应只训练末端输出网络。

### 18.4 教师数据采集位置

最合适的采集点位于 `_solve_cpp_linear_window()`：

```text
normal matrix assembled
rhs assembled
before np.linalg.solve
```

每个样本至少保存：

```text
window_times
node_count
normal
rhs
exact_solution
terminal_cov
has_gnss mask
has_zupt mask
solve_branch
condition diagnostics
```

还应保存实验标签：

```text
normal / outage / delay / zupt
delay_steps
outage interval id
```

避免在主循环中直接逐样本写大量小文件。推荐缓冲后写入分块的 NPZ、HDF5 或 Zarr。

### 18.5 状态归一化

21 维状态单位跨度很大，必须按物理量分组缩放：

$$
\bar x=S_x^{-1}x.
$$

推荐 $S_x$ 至少区分：

- 位置 m；
- 速度 m/s；
- 姿态 rad；
- 陀螺零偏 rad/s；
- 加速度计零偏 m/s²；
- 比例因子无量纲。

正规方程应同步变换：

$$
x=S_x\bar x,
$$

$$
\bar\Lambda=S_x^{\mathsf T}\Lambda S_x,
$$

$$
\bar\eta=S_x^{\mathsf T}\eta.
$$

不能只归一化网络输出而不处理输入矩阵尺度。

### 18.6 严格分片线性网络

若论文要求网络本身为分片线性映射，应优先使用：

- affine layer；
- ReLU 或 leaky ReLU；
- 固定线性拼接和切片；
- 1D convolution 加 ReLU。

应谨慎使用或明确区分：

- softmax；
- sigmoid/tanh；
- input-dependent normalization；
- attention softmax；
- 动态矩阵求逆层。

严格 ReLU MLP 表示连续分片仿射映射：

$$
f_\theta(u)=A_ru+b_r,
\qquad u\in\mathcal R_r.
$$

注意 $\Lambda^{-1}\eta$ 对 $\Lambda$ 不是全局分片线性函数。ReLU 网络只能在训练覆盖的有界区域内近似它。

### 18.7 损失函数

教师监督损失：

$$
\mathcal L_{\mathrm{teacher}}
=
\left\|
W_x(\hat X-X^\star)
\right\|_2^2.
$$

物理一致性损失：

$$
\mathcal L_{\mathrm{normal}}
=
\left\|
W_r(\Lambda\hat X-\eta)
\right\|_2^2.
$$

末端重点损失：

$$
\mathcal L_{\mathrm{terminal}}
=
\left\|
W_t(hat x_{N-1}-x_{N-1}^\star)
\right\|_2^2.
$$

总损失可写为：

$$
\mathcal L
=
\lambda_1\mathcal L_{\mathrm{teacher}}
+\lambda_2\mathcal L_{\mathrm{normal}}
+\lambda_3\mathcal L_{\mathrm{terminal}}.
$$

### 18.8 在线安全回退

网络输出必须经过至少以下检查：

1. 所有元素有限；
2. 各状态组修正不超过物理阈值；
3. 归一化正规方程残差足够小：

$$
\rho
=
\frac{\|\Lambda\hat X-\eta\|_2}
{\|\eta\|_2+\epsilon};
$$

4. 网络解目标函数不能明显差于零修正或快速基线；
5. outage 和 delay mask 与输入窗口一致。

检查失败时必须回退到精确线性求解器，不能直接把异常网络输出反馈到 INS 名义状态。

### 18.9 数据划分

禁止按随机窗口划分训练集和测试集，因为相邻滑窗高度重叠，会产生严重数据泄漏。

应按连续时间段或实验条件划分：

```text
train: 连续前段 + 部分 outage/delay 条件
validation: 不重叠连续中段
test: 不重叠连续后段 + 未见过的 outage/delay 参数
```

若只有当前单一数据集，论文结论必须明确限制在该数据分布内。

---

## 19. 推荐的后续实施阶段

### Stage A：建立回归基线

1. 固定当前 YAML 和输入数据哈希；
2. 保存普通 KF/MHE 当前指标；
3. 保存至少一组 outage 和 delay 指标；
4. 增加 MHE success/fallback/solve-branch 统计；
5. 建立最小自动化测试。

通过标准：任何采集或求解器重构都不改变当前轨迹结果。

### Stage B：导出精确线性求解数据

1. 在正规方程求解前增加可关闭的数据导出器；
2. 导出 $\Lambda$、$\eta$、$X^\star$ 和 mask；
3. 对称性检查：

$$
\frac{\|\Lambda-\Lambda^{\mathsf T}\|_F}
{\|\Lambda\|_F+\epsilon}
<\tau;
$$

4. 检查教师解残差；
5. 禁止默认开启导出，避免显著拖慢正常运行。

### Stage C：先做非神经网络稀疏基线

1. 利用块带状结构重写求解；
2. 避免计算完整 $\Lambda^{-1}$；
3. 只求末端所需协方差块；
4. 与当前稠密解逐窗口对比；
5. 统计速度、内存和轨迹误差。

### Stage D：训练分片线性网络

1. 从固定窗口 $N=10$ 开始；
2. 使用归一化正规方程输入；
3. 输出完整 $210$ 维窗口修正；
4. 联合教师损失和正规方程残差；
5. 使用时间不重叠验证集。

### Stage E：闭环接入

1. 增加 `solver_backend: dense|sparse|pwl`；
2. 仅替换求解步骤；
3. 保留 exact fallback；
4. 对普通、outage、delay、ZUPT 分别回归；
5. 统计闭环误差，而不只统计离线解向量 MSE。

### Stage F：论文评价

至少报告：

- 位置、速度、姿态 RMSE/MAE；
- outage 逐段最大误差和恢复误差；
- delay 下 naive KF、OOSM KF、精确 MHE、网络 MHE；
- 单窗口延迟和完整序列运行时间；
- fallback 比例；
- 正规方程残差；
- 参数量和峰值内存；
- 跨时间段或跨数据集泛化。

---

## 20. 最后检查清单

### 运行前

- [ ] 当前目录是 `C:\Master\MHE\MHE_GINS_py\esMHE`；
- [ ] `mode` 与实验方法一致；
- [ ] outage、delay、ZUPT 开关没有意外同时开启；
- [ ] `starttime` 和 `endtime` 与输入数据重叠；
- [ ] 输出目录中旧结果不会被误认为新结果；
- [ ] 延迟单位是 GNSS 历元，不是 IMU 历元。

### MHE 机制检查

- [ ] 实际调用 `add_gnss_factor_cpp()`；
- [ ] 先验权重来自协方差；
- [ ] 动力学权重来自 $Q_{\mathrm{acc}}$；
- [ ] GNSS 权重来自逐历元标准差；
- [ ] outage 节点没有 GNSS 因子；
- [ ] 输出和反馈使用窗口末端；
- [ ] 迟到观测插回历史节点后执行重传播；
- [ ] MHE fallback 已单独计数。

### 网络替代检查

- [ ] 机械编排和因子构造没有被网络替代；
- [ ] 输入包含 availability mask；
- [ ] 状态和正规方程完成一致缩放；
- [ ] 训练/测试窗口在时间上不重叠；
- [ ] 网络输出通过正规方程残差检查；
- [ ] 异常输出回退到精确求解器；
- [ ] 与稀疏直接求解器比较，而不只与稠密 NumPy 比较。

---

## 21. 一句话交接结论

当前松耦合仓库已经完成稳定的 21 维误差状态 EKF、协方差加权线性滑窗 MHE、GNSS outage、GNSS delay、KF OOSM 和可选 ZUPT 主线；后续分片线性神经网络研究应严格限定为对当前窗口正规方程求解器的可回退近似，并首先建立稀疏直接求解基线和自动化回归测试。
