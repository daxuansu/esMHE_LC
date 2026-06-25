# 1) 滑窗变量与误差状态定义

设窗口节点数为 $K$（即 `len(nodes_)`），每个节点误差维度为 $21$，顺序为：

$$
\delta x_k =
\begin{bmatrix}
\delta p_k^{n} &
\delta v_k^{n} &
\delta \phi_k^{n} &
\delta b_{g,k} &
\delta b_{a,k} &
\delta s_{g,k} &
\delta s_{a,k}
\end{bmatrix}^{\top}
\in \mathbb{R}^{21}
$$

其中：

- $\delta p^n,\ \delta v^n \in \mathbb{R}^3$（NED）
- $\delta \phi^n \in \mathbb{R}^3$（SO(3) 旋转向量）
- 其余为陀螺/加计偏置与尺度因子误差

整窗优化变量为：

$$
\Delta =
\begin{bmatrix}
\delta x_0^\top &
\delta x_1^\top &
\cdots &
\delta x_{K-1}^\top
\end{bmatrix}^\top
\in \mathbb{R}^{21K}
$$

名义状态与误差的 boxplus / boxminus（对应 `_apply_delta` 与 `_state_to_delta`）：

$$
x_k = \bar x_k \boxplus \delta x_k, \qquad
\delta x = x_a \boxminus x_b
$$

其中姿态误差采用：

$$
\delta\phi = \log\!\left(C_a C_b^\top\right), \qquad
C(x \boxplus \delta x)=\exp(\delta\phi)\,C(\bar x)
$$

位置误差通过局部曲率矩阵转换：

$$
\delta p^n = D_R(\bar p)\,(p-\bar p), \qquad
p = \bar p + D_R^{-1}(\bar p)\,\delta p^n
$$

---

# 2) 总体目标函数（非线性最小二乘）

`least_squares` 求解的是：

$$
\min_{\Delta}\ \|r(\Delta)\|_2^2
$$

其中残差向量由三部分拼接：

$$
r(\Delta)=
\begin{bmatrix}
r_{\text{prior}} \\
r_{\text{gnss},0} \\
\vdots \\
r_{\text{gnss},K-1} \\
r_{\text{dyn},0} \\
\vdots \\
r_{\text{dyn},K-2}
\end{bmatrix}
$$

等价加权和形式为：

$$
\min_{\Delta}\ 
\|r_{\text{prior}}\|^2
+
\sum_{k=0}^{K-1}\|r_{\text{gnss},k}\|^2
+
\sum_{k=0}^{K-2}\|r_{\text{dyn},k}\|^2
$$

---

# 3) 先验 / 到达代价（作用在窗口首节点）

若启用 `arrival_cost` 且有到达协方差：

$$
r_{\text{prior}}=\frac{\delta x_0-\mu_a}{\sigma_a},
\qquad
\mu_a=\bar x_0\boxminus x_a^{\text{ref}}
$$

其中 $\sigma_a$ 来自到达协方差对角白化（代码中为对角近似 + `arrival_alpha` + `arrival_min_std`）。

否则退化为固定先验标准差：

$$
r_{\text{prior}}=\frac{\delta x_0}{\sigma_{\text{prior}}}
$$

$$
\sigma_{\text{prior}}=
\begin{bmatrix}
\sigma_p &
\sigma_v &
\sigma_\phi &
\sigma_{bg} &
\sigma_{ba} &
\sigma_{sg} &
\sigma_{sa}
\end{bmatrix}
$$

---

# 4) GNSS 观测残差（每个节点）

先定义杆臂与天线预测位置（`use_antlever`, `lever_scale`, `lever_sign`）：

$$
\ell_b = s_\ell \,(q_\ell \odot \ell_{b,0}) \qquad (\text{或 } 0)
$$

$$
\ell_n = C_{bn}\ell_b, \qquad
\ell_{\text{geo}}=D_R^{-1}(p)\,\ell_n
$$

$$
p_{\text{ant}}=p+\ell_{\text{geo}}, \qquad
d_z = D_R(p)\,\bigl(p_{\text{ant}}-p^{\text{gnss}}_{\text{blh}}\bigr)
$$

## 位置项（`use_gnss_pos`）

$$
r_p=\frac{d_z}{\sigma_p^{\text{eff}}}
$$

其中 $\sigma_p^{\text{eff}}$ 按 `gnss_pos_*` 参数缩放与下限约束。

## 速度项（`use_gnss_vel` 且 `gnss.has_vel`）

先定义预测速度：

$$
v_{\text{pred}} = v
$$

若启用 `use_antlever_vel_term`，且可由 IMU 得到角速度 $\omega_b$：

$$
v_{\text{pred}}=v + C_{bn}(\omega_b\times \ell_b)
$$

创新为：

$$
e_v=v_{\text{pred}}-v^{\text{gnss}}
$$

低速时放大标准差（`gnss_vel_min`, `gnss_vel_lowspd_max_std_scale`），并做创新门限截断（`gnss_vel_innov_gate`）后归一化：

$$
r_v=\frac{\tilde e_v}{\sigma_v^{\text{eff}}}
$$

## 航向项（`use_gnss_course` 且 `gnss.has_course`）

仅当水平速度 $s_h \ge v_{\min}$ 时启用：

$$
e_\psi = \mathrm{wrapToPi}(\psi-\psi^{\text{gnss}})
$$

$$
\sigma_\psi^{\text{eff}}=\sigma_{\psi,0}\cdot
\mathrm{clip}\!\left(
\frac{v_{\min}}{\max(s_h,\epsilon)},
\alpha_{\min},
\alpha_{\max}
\right)
$$

$$
r_\psi=\frac{e_\psi}{\sigma_\psi^{\text{eff}}}
$$

否则该项不进入残差（这就是你看到 `dim_course = 0` 的直接机制）。

## 弱垂向速度项（`weak_vd_enable` 且 `use_weak_vd`）

$$
\sigma_{vd}^{\text{eff}}=\sigma_{vd,0}\cdot
\mathrm{clip}\!\left(
\frac{s_h}{s_{\text{ref}}},
\beta_{\min},
\beta_{\max}
\right)\cdot
\gamma_{\text{hasVel}}
$$

$$
r_{vd}=\frac{v_D}{\sigma_{vd}^{\text{eff}}}
$$

最终：

$$
r_{\text{gnss},k}=
\begin{bmatrix}
r_p \\
r_v \\
r_\psi \\
r_{vd}
\end{bmatrix}
$$

按开关与条件自动拼接，维度可变。

---

# 5) 动力学残差（节点间）

节点 $k \to k+1$ 使用 `nodes_[k+1]["imu"]` 这段 IMU。标准差向量：

$$
\sigma_{\text{dyn},k}=
\begin{bmatrix}
\sigma_{p,\text{dyn}},
\sigma_{v,\text{dyn}},
\sigma_{\phi,\text{dyn}},
\sigma_{bg}(dt),
\sigma_{ba}(dt),
\sigma_{sg}(dt),
\sigma_{sa}(dt)
\end{bmatrix}
$$

其中随机游走项按 $dt$ 缩放。

有两种模式（`dyn_residual_mode`）：

## 线性模式 `linear`

$$
r_{\text{dyn},k}=
\frac{\delta x_{k+1}-\Phi_k\,\delta x_k}{\sigma_{\text{dyn},k}}
$$

## 非线性缺陷模式 `nonlinear_defect`（当前默认）

$$
\hat x_{k+1}=f(x_k,u_{k\to k+1})
$$

$$
e_{\text{dyn},k}=x_{k+1}\boxminus \hat x_{k+1}
$$

$$
r_{\text{dyn},k}=\frac{e_{\text{dyn},k}}{\sigma_{\text{dyn},k}}
$$

---

# 6) 外层重线性化（当前“整窗迭代”）

当前实现不是单次求解，而是外层迭代 $j=1,\dots,J$：

1. 以当前名义轨迹 $\{\bar x_k^{(j)}\}$ 构建残差；
2. 求解

   $$
   \Delta^{(j)}=\arg\min_\Delta \|r^{(j)}(\Delta)\|^2
   $$

3. 生成优化状态

   $$
   x_k^{(j)}=\bar x_k^{(j)} \boxplus \delta x_k^{(j)}
   $$

4. 用首节点 $x_0^{(j)}$ 重新 INS 传播整窗，得到下一轮名义轨迹 $\{\bar x_k^{(j+1)}\}$；
5. 若

   $$
   \max_k \left\|x_k^{(j)}\boxminus \bar x_k^{(j)}\right\| < \text{tol}
   $$

   则停止。

---

# 7) 本质上这是一个什么问题

这是一个滑窗、带可切换观测项与动力学模型的非线性最小二乘 MHE：

$$
\boxed{
\min_{\Delta\in\mathbb{R}^{21K}}
\|r_{\text{prior}}\|^2
+\sum_k \|r_{\text{gnss},k}\|^2
+\sum_k \|r_{\text{dyn},k}\|^2
}
$$

无显式等式/不等式约束（通过残差惩罚实现软约束），由 `scipy.optimize.least_squares` 求解，支持 `jac_sparsity` 稀疏结构。
