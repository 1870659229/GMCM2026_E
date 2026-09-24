"""云端实例 SSH/SFTP 工具（paramiko）：探测环境、执行远程命令、上传/回传文件。

用途：本项目在恒源云 GPU 实例上跑 Q2 训练时的操作入口。
`execute_command` 无法响应密码提示，故统一走本脚本（密码由环境变量传入，不落盘）。

用法：
  python code/cloud_ssh.py info
  python code/cloud_ssh.py exec "<shell 命令>"
  python code/cloud_ssh.py put <本地路径> <远程路径> [--budget 240]
  python code/cloud_ssh.py get <远程路径> <本地路径>

连接参数取自环境变量：GMCM_SSH_HOST / GMCM_SSH_PORT / GMCM_SSH_USER / GMCM_SSH_PASS
（实例用完即释放，不要把密码写进仓库文件）
"""

from __future__ import annotations

import argparse
import logging
import os
import posixpath
import shlex
import sys
import time
from pathlib import Path
from typing import Optional

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cloud_ssh")

HOST_ENV, PORT_ENV, USER_ENV, PASS_ENV = ("GMCM_SSH_HOST", "GMCM_SSH_PORT",
                                          "GMCM_SSH_USER", "GMCM_SSH_PASS")
DEFAULT_USER = "root"
CONNECT_TIMEOUT = 25
CHUNK_BYTES = 8 * 1024 * 1024
LOG_EVERY_BYTES = 128 * 1024 * 1024

# 一次性的环境探测命令（GPU / Python / torch / 磁盘 / 资源）
INFO_CMD = (
    'echo "== GPU =="; nvidia-smi --query-gpu=name,memory.total,driver_version '
    '--format=csv,noheader; '
    'echo "== CUDA 运行时 =="; nvcc --version 2>/dev/null | tail -2 || echo "(无 nvcc)"; '
    'echo "== Python =="; which python; python -V; '
    'echo "== torch =="; python -c "import torch;print(torch.__version__, '
    '\'cuda=\'+str(torch.cuda.is_available()), \'cudart=\'+str(torch.version.cuda))"; '
    'echo "== 关键依赖 =="; python -c "import numpy,pandas,transformers;'
    'print(\'numpy\',numpy.__version__,\'| pandas\',pandas.__version__,'
    '\'| transformers\',transformers.__version__)"; '
    'echo "== 资源 =="; nproc; free -g | head -2; '
    'echo "== 磁盘 =="; df -h / /root /hy-tmp 2>/dev/null'
)


def connect() -> paramiko.SSHClient:
    """建立 SSH 连接（密码来自环境变量）。"""
    host = os.environ.get(HOST_ENV)
    if not host:
        raise SystemExit(f"缺少环境变量 {HOST_ENV}（需 GMCM_SSH_HOST/PORT/USER/PASS）")
    port = int(os.environ.get(PORT_ENV, "22"))
    user = os.environ.get(USER_ENV, DEFAULT_USER)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(hostname=host, port=port, username=user,
                   password=os.environ.get(PASS_ENV),
                   timeout=CONNECT_TIMEOUT, banner_timeout=CONNECT_TIMEOUT,
                   auth_timeout=CONNECT_TIMEOUT)
    logger.info("已连接 %s@%s:%d", user, host, port)
    return client


def run(client: paramiko.SSHClient, command: str) -> int:
    """执行远程命令并回显输出，返回退出码。"""
    _, stdout, stderr = client.exec_command(command)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    if out:
        sys.stdout.write(out if out.endswith("\n") else out + "\n")
    if err.strip():
        sys.stdout.write("[stderr] " + (err if err.endswith("\n") else err + "\n"))
    sys.stdout.flush()
    return stdout.channel.recv_exit_status()


def put(client: paramiko.SSHClient, local: Path, remote: str, budget: float,
        resume: bool = False) -> bool:
    """上传文件；resume=True 时断点续传，否则整体覆盖（默认）。budget<=0 表示不限时。"""
    if not local.is_file():
        raise SystemExit(f"本地文件不存在：{local}")
    size = local.stat().st_size
    sftp = client.open_sftp()
    sent = 0
    if resume:
        try:
            sent = int(sftp.stat(remote).st_size)
        except IOError:
            sent = 0
        if sent >= size:
            logger.info("远程已完整（%.1f MB），无需上传", size / 1048576)
            sftp.close()
            return True
    logger.info("开始上传 %s → %s（%.1f MB%s）", local.name, remote, size / 1048576,
                f"，从 {sent / 1048576:.1f} MB 续传" if sent else "")

    t0 = time.time()
    next_log = LOG_EVERY_BYTES
    # 关键：sent==0 必须用 "wb" 截断重建。若用 "ab"，远程已有同名文件时会在其尾部追加，
    # 造成新旧内容拼接的文件损坏（曾把 config.py 写坏过一次）。
    mode = "ab" if sent else "wb"
    with sftp.open(remote, mode) as rf, local.open("rb") as lf:
        lf.seek(sent)
        while sent < size:
            data = lf.read(CHUNK_BYTES)
            if not data:
                break
            rf.write(data)
            sent += len(data)
            if sent >= next_log:
                logger.info("  进度 %.1f%%  %.1f / %.1f MB（%.1f MB/s）",
                            100 * sent / size, sent / 1048576, size / 1048576,
                            (sent - (next_log - LOG_EVERY_BYTES)) / 1048576
                            / max(time.time() - t0, 1e-6))
                next_log += LOG_EVERY_BYTES
            if budget > 0 and time.time() - t0 > budget:
                logger.info("已达时间预算 %.0fs，暂停在 %.1f%%；重跑本命令即可续传",
                            budget, 100 * sent / size)
                break
    sftp.close()
    elapsed = max(time.time() - t0, 1e-6)
    if sent >= size:
        logger.info("上传完成：%.1f MB，用时 %.0fs（平均 %.2f MB/s）",
                    size / 1048576, elapsed, sent / 1048576 / elapsed)
        return True
    logger.info("未传完：%.1f / %.1f MB", sent / 1048576, size / 1048576)
    return False


def get(client: paramiko.SSHClient, remote: str, local: Path) -> None:
    """下载文件（远程可为文件或目录，目录则递归）。"""
    sftp = client.open_sftp()
    local.parent.mkdir(parents=True, exist_ok=True)
    sftp.get(remote, str(local))
    sftp.close()
    logger.info("已下载 %s → %s", remote, local)


def main() -> int:
    ap = argparse.ArgumentParser(description="云端 SSH/SFTP 工具")
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("info", help="探测远程环境（GPU/Python/torch/磁盘）")
    p_exec = sub.add_parser("exec", help="执行远程命令")
    p_exec.add_argument("command")
    p_put = sub.add_parser("put", help="上传文件（默认整体覆盖，--resume 走断点续传）")
    p_put.add_argument("local")
    p_put.add_argument("remote")
    p_put.add_argument("--budget", type=float, default=0.0, help="秒；到点暂停以便续传")
    p_put.add_argument("--resume", action="store_true", help="断点续传（默认整体覆盖）")
    p_get = sub.add_parser("get", help="下载文件")
    p_get.add_argument("remote")
    p_get.add_argument("local")
    args = ap.parse_args()

    client = connect()
    try:
        if args.action == "info":
            return run(client, INFO_CMD)
        if args.action == "exec":
            return run(client, args.command)
        if args.action == "put":
            parent = posixpath.dirname(args.remote)
            if parent:
                run(client, f"mkdir -p {shlex.quote(parent)}")
            ok = put(client, Path(args.local), args.remote, args.budget,
                     resume=args.resume)
            return 0 if ok else 2
        get(client, args.remote, Path(args.local))
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
