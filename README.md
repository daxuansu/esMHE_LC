# Python版本KF-GINS

## 简介

[KF-GINS](https://github.com/i2Nav-WHU/KF-GINS) 实现了经典的GNSS/INS松组合导航解算，其包含了相应的 [C++版本](https://github.com/i2Nav-WHU/KF-GINS) 和 [Matlab版本](https://github.com/i2Nav-WHU/KF-GINS-Matlab) 。适合初学者学习理解组合导航算法，本项目旨在补充其相应的Python版本，用以笔者自己学习理解，以及和感兴趣的其他初学者一同交流。

> **注意：该项目并非 [KFGINS](https://github.com/i2Nav-WHU/KFGINS) 官方版本。**

## 1. 使用说明

### 1.1 安装依赖
```shell
conda create --name kf-gins-env --file requirements.txt
```
或者手动安装以下内容：
```shell
# using conda
conda install matplotlib numpy pyyaml scipy
# or using pip
pip install matplotlib numpy pyyaml scipy
```

### 1.2 执行命令
```shell
python src/kf_gins.py --conf ./dataset/kf-gins.yaml
```

### 1.3 运行模式
配置文件 `dataset/kf-gins.yaml` 中新增 `mode` 字段：
- `KF`：默认卡尔曼滤波
- `MHE`：移动视界估计

`MHE` 模式可在 `mhe` 节点下调整滑窗长度、随机游走强度等参数。
本分支的 MHE 采用 **名义 INS + 误差状态 MHE**：
- 名义状态用 INS 传播；
- MHE 优化误差状态（$\delta x$）并在 GNSS 时刻进行误差反馈；
- 只替换 KF 的更新部分，其它流程与原 KF-GINS 保持一致。

运行输出会按模式分目录保存：
- `dataset/KF/`：KF 输出
- `dataset/MHE/`：MHE 输出

## 2. 致谢

- 本项目感谢武汉大学卫星导航定位技术研究中心多源智能导航实验室(i2Nav)牛小骥教授团队开源的 KF-GINS 软件平台；
- 感谢Github上的开源项目：[py_IMU](https://github.com/Dennissy23/py_IMU)。

## 3. 联系方式
如有问题、错误报告或功能请求，请在 [GitHub 仓库](https://github.com/salmoshu/KF-GINS-Py) 上提交 Issue。通用问题可联系 [winchell.hu@outlook.com](mailto:winchell.hu@outlook.com)。
