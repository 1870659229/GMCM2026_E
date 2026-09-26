# 云端 GPU 实例环境版本记录（真实实测，含证据）

> 用途：论文「方案可复现性说明」与实验环境留档。此前的记录只有租机手册的**选型建议**，
> 没有实测回执；本文件由 2026-09-24 实例 `i-1.gpushare.com:35063` 上直接执行
> `cloud_ssh.py exec` 采集，输出见下方命令。

## 1. 实例清单

| 项 | 值 | 采集方式 |
|---|---|---|
| 平台 | 恒源云 gpushare.com（按量计费） | CLOUD_GPU_PLAN.md |
| GPU | NVIDIA GeForce RTX 3090（24 GB）×1 | `nvidia-smi --query-gpu=name,memory.total` |
| 显卡驱动 | 570.195.03 | `nvidia-smi --query-gpu=driver_version` |
| CPU | 128 核 | `nproc` |
| 内存 | 503 GB（free -g total） | `free -g` |
| 系统盘 | overlay 30 GB | `df -h` |
| 数据盘 | `/dev/nvme1n1p1` 50 GB，挂载 `/hy-tmp` | `df -h` |

## 2. 软件版本（实测）

| 组件 | 版本 | 备注 |
|---|---|---|
| Python | **3.11.14** | `/usr/local/bin/python`（另有 `/usr/bin/python3.10`） |
| PyTorch | **2.9.1+cu128** | `pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128` |
| PyTorch 编译 CUDA | 12.8 | `torch.version.cuda` |
| cuDNN | 91002（9.10.2） | `torch.backends.cudnn.version()` |
| numpy | 2.2.6 | pip 最新 |
| pandas | 3.0.6 | pip 最新 |
| transformers | **5.9.0** | 显式锁定，与本机验证环境一致（`pip install transformers==5.9.0`） |
| pip | 24.0 | 镜像自带 |
| glibc | 2.35 | `platform.libc_ver()` |
| CUDA 可用性 | `torch.cuda.is_available() == True`，设备名 RTX 3090 | 自检通过 |

采集命令：

```bash
GMCM_SSH_HOST=<host> GMCM_SSH_PORT=<port> GMCM_SSH_USER=root GMCM_SSH_PASS=<pass> \
  python code/cloud_ssh.py exec 'python -c "
import sys, platform, torch, numpy, pandas, transformers
print(sys.version.split()[0], torch.__version__, torch.version.cuda,
      torch.backends.cudnn.version(), numpy.__version__, pandas.__version__,
      transformers.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"'
```

## 3. 镜像事实（重要修正）

- 本次创建实例时实际使用的是**裸镜像**（无预装 torch）：首次探测报 `ModuleNotFoundError: No module named 'torch'`，
  `pandas` 亦缺失。因此 torch 与依赖均为**本次自行安装**，不存在"镜像自带 torch 被跳过"的情况。
- `reports/CLOUD_GPU_PLAN.md:42-46` 记载的「选 PyTorch 2.9.1 / CUDA 12.8 官方镜像、自带 torch 则跳过安装」
  属于**选型建议**；实际镜像不含 torch，装机步骤等价于该手册里的「裸镜像兜底」分支（但 CUDA 版本由 cu121 改为 cu128，
  与本实例驱动 570 匹配）。
- 与上一次（2026-09-24 白天跑 t8/M3S 的实例）的差异：上次实例的 torch 版本**无落盘证据**，
  仅能从日志路径 `/usr/local/lib/python3.11/dist-packages/torch/` 确认 Python 为 3.11。
  故本次起，环境版本按本文件留档，避免再次出现"只能靠推断"。

## 4. 装机流程（本次实测，2026-09-24 18:17 至 18:36）

| 步骤 | 命令 | 实测结果 |
|---|---|---|
| 1 探测 | `cloud_ssh.py info` | 裸环境，`No module named 'torch'` |
| 2 装 torch | `pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128` | 901 MB 主体 + 170 MB triton，约 3 分钟（4 MB/s） |
| 3 装依赖 | `pip install transformers==5.9.0 numpy pandas` | numpy 2.2.6 / pandas 3.0.6 |
| 4 装 modelscope | `pip install modelscope` | 1.40.1（下载 BERT 用） |
| 5 上传数据包 | `cloud_ssh.py put output/q2/cloud/q2_cloud.tar.gz /root/gmcm/` | 60.8 MB / 482 s（**0.13 MB/s**，上行是瓶颈） |
| 6 下载 BERT | `python cloud_bert_setup.py` | 440 MB，约 20 s（26 MB/s，魔搭直连） |
| 7 GPU 自检 | `t17_variant_gpu.py`（64 样本 1 轮） | 8.3 s 跑通，`device=cuda`、bf16 AMP 生效 |

数据包完整性：本地与远端 md5 均为 `ea818b5f3a287eb390bfb7d335c5e7fc`。

## 5. 踩坑记录：Git Bash 会把远端路径改写成 Windows 路径

`cloud_ssh.py put <本地> /root/gmcm/xxx` 在 **Git Bash** 下执行时，MSYS 路径转换把远端参数
`/root/gmcm/q2_cloud.tar.gz` 改写成了
`C:/Users/<user>/.workbuddy/binaries/PortableGit/versions/1.2.0/root/gmcm/q2_cloud.tar.gz`，
文件被 SFTP 写到了远端的畸形目录 `/root/C:/Users/.../root/gmcm/` 下（`ls /root/gmcm` 看起来"什么都没传"）。

**修复**：调用时禁用路径转换，并事后校验 md5：

```bash
MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' GMCM_SSH_HOST=... python code/cloud_ssh.py put <本地> /root/gmcm/<文件>
# 远端：find /root -name "<文件>" -printf "%s %p\n"  ← 确认落盘位置
```

注意 `exec "mkdir -p /root/gmcm/logs"` 这类**整串命令**不受影响（转换只作用于独立参数）。

## 6. 对本项目的影响

- `t17_variant_gpu.py` 只依赖纯 PyTorch 与 transformers 的 `AutoModel` 接口，
  与本机（CPU 档）行为差异仅来自设备与数值内核；base 变体在 GPU 上的结果预期与 t8 同量级，
  **但不同 torch 版本不保证逐位一致**（GPU 归约顺序本就不确定）。
- 保存软概率（`valid_pred.npz`）后再做种子集成与阈值标定，可规避单次运行的数值抖动。
