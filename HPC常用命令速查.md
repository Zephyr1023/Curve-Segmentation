# 超算集群常用操作命令速查

本文档整理 PBS 作业系统、GPU 队列、文件上传下载、环境管理、训练日志查看等常用命令。示例以当前项目为主：

```bash
项目目录: /home/huajin001/Mamba3
数据目录: /home/huajin001/Mamba3/全部数据_split
项目号: cceb_shixuan.leong
常用 GPU 队列: gpu_a40, gpu_a100
```

实际使用时，把 `JOBID`、`project_code`、`username`、`server`、路径等替换成自己的信息。

---

## 1. 登录与基础目录操作

```bash
ssh username@cluster_address
```

登录超算集群。`username` 是你的集群账号，`cluster_address` 是登录节点地址。

```bash
pwd
```

查看当前所在目录。

```bash
ls
```

查看当前目录下的文件和文件夹。

```bash
ls -lh
```

以易读格式显示文件大小，例如 KB、MB、GB。

```bash
ls -lt
```

按修改时间排序，最新文件排在最前面。常用于查看最新日志或最新 checkpoint。

```bash
cd /home/huajin001/Mamba3
```

进入项目目录。

```bash
mkdir -p training_logs
```

创建目录。如果目录已存在，不会报错。

```bash
du -sh .
```

查看当前目录总大小。

```bash
du -sh *
```

查看当前目录下每个文件或文件夹的大小。

```bash
df -h
```

查看磁盘空间使用情况。

---

## 2. 文件查看与搜索

```bash
cat file.txt
```

一次性输出整个文件内容。适合查看短文件。

```bash
less file.txt
```

分页查看文件。按 `q` 退出。

```bash
head -n 40 file.txt
```

查看文件前 40 行。

```bash
tail -n 80 file.txt
```

查看文件最后 80 行。

```bash
tail -f training_logs/latest.log
```

实时追踪日志输出。按 `Ctrl+C` 退出追踪，不会终止后台训练任务。

```bash
grep -n "Epoch" training_logs/*.log
```

在日志中搜索包含 `Epoch` 的行，并显示行号。

```bash
grep -nE "Val|Loss|point_acc|curve_success" training_logs/*.log
```

搜索验证结果、loss 和关键指标。

```bash
find . -name "*.pth"
```

查找当前目录及子目录下所有 `.pth` 文件。

```bash
find . -name "best*.pt" -o -name "best*.pth"
```

查找常见最佳模型权重文件。

---

## 3. 压缩与解压数据集

```bash
zip -r 全部数据_split.zip 全部数据_split
```

把 `全部数据_split` 文件夹压缩成 zip 文件。

```bash
unzip 全部数据_split.zip
```

解压到当前目录。

```bash
unzip /home/huajin001/Mamba3/全部数据_split.zip -d /home/huajin001/Mamba3/
```

把 zip 文件解压到指定目录。`-d` 后面是目标文件夹。

```bash
unzip -q 全部数据_split.zip -d /home/huajin001/Mamba3/
```

静默解压，减少终端输出。

```bash
tar -czf dataset.tar.gz 全部数据_split
```

把文件夹压缩成 `.tar.gz`，Linux 集群上更常用。

```bash
tar -xzf dataset.tar.gz
```

解压 `.tar.gz` 文件到当前目录。

---

## 4. 上传与下载文件

以下命令通常在本地电脑终端运行，而不是在集群终端运行。

```bash
scp local_file username@cluster_address:/home/huajin001/Mamba3/
```

上传单个文件到集群项目目录。

```bash
scp -r local_folder username@cluster_address:/home/huajin001/Mamba3/
```

递归上传整个文件夹。

```bash
scp username@cluster_address:/home/huajin001/Mamba3/mamba3_curve.out .
```

从集群下载文件到本地当前目录。

```bash
scp -r username@cluster_address:/home/huajin001/Mamba3/checkpoints_cluster_curve_a40_stage1_512 .
```

从集群下载整个 checkpoint 文件夹。

```bash
rsync -avP local_folder/ username@cluster_address:/home/huajin001/Mamba3/local_folder/
```

断点续传上传文件夹。`-P` 可以显示进度并支持中断后继续传。

```bash
rsync -avP username@cluster_address:/home/huajin001/Mamba3/training_logs/ ./training_logs/
```

把集群日志目录同步到本地。

---

## 5. Conda 和 Python 环境

```bash
module avail
```

查看集群可用软件模块。

```bash
module load anaconda2025/2025-gpu
```

加载 GPU 版 Anaconda 模块。

```bash
eval "$(/usr/local/anaconda2025/bin/conda shell.bash hook)"
```

初始化 conda shell，使 `conda activate` 可用。

```bash
conda env list
```

查看已有 conda 环境。

```bash
conda activate mamba3-curve
```

激活当前项目训练环境。

```bash
python --version
```

查看 Python 版本。

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

检查 PyTorch 版本和 CUDA 是否可用。

```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

查看当前可用 GPU 名称。

```bash
pip list | grep torch
```

查看 torch 相关包版本。

```bash
python -m py_compile train.py dataset.py evaluate.py
```

检查 Python 文件是否有语法错误。

---

## 6. GPU 状态检查

```bash
nvidia-smi
```

查看 GPU 型号、显存占用、驱动版本和当前运行进程。

```bash
watch -n 5 nvidia-smi
```

每 5 秒刷新一次 GPU 状态。按 `Ctrl+C` 退出。

```bash
nvidia-smi -L
```

列出节点上的 GPU。

---

## 7. PBS 队列与资源查看

```bash
qstat -Q
```

查看所有队列状态，包括队列是否启用、正在运行和排队的作业数量。

```bash
pbsnodes -aSj
```

查看节点资源概览。

```bash
qstat -B
```

查看 PBS server 状态。

```bash
qstat -q
```

查看队列摘要。

常见队列示例：

```bash
gpu_a40
gpu_a100
gpu_v100
gpu_h100
qintel_wfly
qamd_wfly
```

GPU 队列是否能用，取决于项目号权限。若 `qsub` 返回 `Unauthorized Request`，通常是项目号或队列权限不匹配。

---

## 8. 提交 PBS 作业

```bash
qsub Mamba3.pbs
```

提交默认训练脚本。

```bash
qsub Mamba3_a100.pbs
```

提交 A100 版本训练脚本。仅在项目有 `gpu_a100` 权限时使用。

```bash
qsub -P cceb_shixuan.leong Mamba3.pbs
```

提交时显式指定项目号。

```bash
qsub -q gpu_a40 Mamba3.pbs
```

提交时显式指定队列。若 PBS 文件中已有 `#PBS -q`，通常不需要这样写。

```bash
qsub -I -P cceb_shixuan.leong -q gpu_a40 -l select=1:ncpus=4:ngpus=1 -l walltime=00:20:00
```

申请一个交互式 GPU 作业，用于测试环境、调试 CUDA 或短时间试跑。

```bash
qsub -I -P cceb_shixuan.leong -q gpu_a100 -l select=1:ncpus=4:ngpus=1 -l walltime=00:20:00
```

申请 A100 交互式作业。若无权限，会提示 `Unauthorized Request`。

---

## 9. 查看作业状态

```bash
qstat -u $USER
```

查看当前用户的所有作业。

```bash
qstat
```

查看当前可见作业队列。

```bash
qstat -f JOBID
```

查看正在运行或排队作业的详细信息。

```bash
qstat -x -f JOBID
```

查看已经结束的历史作业详情。

```bash
qstat -H -f JOBID
```

有些集群支持用 `-H` 查看历史作业。

```bash
qstat -u $USER | grep Mamba3
```

只查看当前用户的 Mamba3 相关作业。

PBS 状态常见含义：

```text
Q: Queued，排队中
R: Running，正在运行
H: Held，被挂起
F: Finished，已结束
E: Exiting，正在退出
```

---

## 10. 取消作业

```bash
qdel JOBID
```

取消指定作业。

```bash
qdel 3307029
```

取消作业号为 `3307029` 的作业。

```bash
qdel $(qstat -u $USER | awk 'NR>5 {print $1}')
```

取消当前用户所有 PBS 作业。谨慎使用。

---

## 11. 查看训练日志

```bash
cd /home/huajin001/Mamba3
```

进入项目目录。

```bash
tail -f mamba3_curve.out
```

实时查看 PBS 标准输出。

```bash
tail -f mamba3_curve.err
```

实时查看 PBS 错误输出。

```bash
ls -lt training_logs | head
```

查看最新训练日志文件。

```bash
tail -f $(ls -t training_logs/*.log | head -n 1)
```

实时追踪最新日志文件。

```bash
grep -nE "Epoch|Val|point_acc|curve_success|coord_mae" $(ls -t training_logs/*.log | head -n 1)
```

从最新训练日志中提取 epoch、验证指标和坐标评估指标。

```bash
tail -n 200 $(ls -t training_logs/*.log | head -n 1)
```

查看最新日志最后 200 行。

---

## 12. 当前项目训练常用命令

```bash
cd /home/huajin001/Mamba3
```

进入 Mamba3 项目目录。

```bash
qsub Mamba3.pbs
```

提交 A40 训练任务。

```bash
qsub Mamba3_a100.pbs
```

提交 A100 训练任务。

```bash
qstat -u $USER
```

查看任务是否排队或运行。

```bash
tail -f $(ls -t training_logs/checkpoints_cluster_curve_*.log | head -n 1)
```

实时追踪最新训练日志。

```bash
grep -nE "Val-EMA|point_acc|curve_success|coord_mae|centerline_f1" training_logs/*.log
```

查看关键验证指标。

```bash
find . -maxdepth 2 -type f -name "*.pth" -o -name "*.pt"
```

查找模型权重文件。

---

## 13. 常见报错与排查

### Unauthorized Request

```text
qsub: Unauthorized Request
```

常见原因：

- 项目号 `#PBS -P` 不正确。
- 项目号没有对应 GPU 队列权限。
- 请求了无权限队列，例如没有 `gpu_a100` 权限却提交到 `gpu_a100`。

排查命令：

```bash
qstat -Q
grep -nE "^#PBS -P|^#PBS -q|^#PBS -l select|^#PBS -l walltime" Mamba3.pbs
```

### CUDA 不可用

```text
cuda available: False
```

常见原因：

- 没有申请 GPU 资源。
- 在登录节点运行了 GPU 检查。
- PyTorch CUDA 版本和节点驱动不兼容。

排查命令：

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 作业很快失败

```bash
qstat -x -f JOBID
tail -n 200 mamba3_curve.err
tail -n 200 mamba3_curve.out
```

先看历史作业详情，再看错误输出和标准输出。

### Conda 环境不存在

```text
EnvironmentNameNotFound
```

排查命令：

```bash
conda env list
```

如果环境名不是 `mamba3-curve`，需要修改 PBS 文件中的：

```bash
export CONDA_ENV="${CONDA_ENV:-mamba3-curve}"
```

### 日志没有刷新

可能原因：

- 程序还在加载数据。
- 任务还没进入训练循环。
- 查看了旧日志文件。

推荐命令：

```bash
ls -lt training_logs | head
tail -f $(ls -t training_logs/*.log | head -n 1)
```

---

## 14. 安全操作习惯

```bash
pwd
```

删除或移动文件前，先确认当前目录。

```bash
ls -lh
```

删除前先确认文件大小和文件名。

```bash
rm file.txt
```

删除单个文件。谨慎使用。

```bash
rm -r folder_name
```

删除文件夹。非常谨慎使用。

```bash
rm -rf folder_name
```

强制递归删除。除非非常确定，否则不要使用。

建议优先移动到备份目录：

```bash
mkdir -p backup
mv old_file backup/
```

---

## 15. 推荐训练监控流程

提交任务：

```bash
cd /home/huajin001/Mamba3
qsub Mamba3.pbs
```

查看是否运行：

```bash
qstat -u $USER
```

查看最新日志：

```bash
tail -f $(ls -t training_logs/*.log | head -n 1)
```

查看关键指标：

```bash
grep -nE "Val-EMA|coord_mae|point_acc|curve_success|centerline_f1" $(ls -t training_logs/*.log | head -n 1)
```

训练失败时查看：

```bash
qstat -x -f JOBID
tail -n 200 mamba3_curve.err
tail -n 200 mamba3_curve.out
```

