# FCAL 实验

在工作区根目录运行：

```bash
./fcal-project/run.sh
```

启动脚本使用名为 `fcal` 的 Python 3.11 Conda 环境。启动时会检查当前进程能看到的所有 NVIDIA GPU，默认使用通过 CUDA 算子及精度检查的设备。脚本按需安装 PyTorch 2.8.0 的 CUDA 12.8 构建，已有 CPU 版时也会在驱动可用后自动替换。若没有可用 GPU，实验会报错退出。

依赖安装完成后，默认实验可离线运行。它在 GPU 上预训练小型 Qwen2、全参数微调四个示例专家，再运行 2 → 3 → 4 的联邦实验。启动器在同一台机器上为每张所选 GPU 启动一个 PyTorch DistributedDataParallel 进程，用 NCCL 同步同一客户端训练步骤的梯度。验证集也分片到各进程，汇总后用于阶段验收。联邦客户端依次训练，LoRA 聚合和文件保存由第 0 个进程负责。

`batch_size` 是每张卡的批量大小，总批量等于该值乘以所选 GPU 数。每张卡都需要容纳当前客户端的完整教师和学生模型，以及训练所需显存。默认结果写入 `fcal-project/runs/<时间戳>/`。

```bash
./fcal-project/run.sh --devices 0,2
./fcal-project/run.sh --devices 1
./fcal-project/run.sh --stages 1
./fcal-project/run.sh --capacity
./fcal-project/run.sh --config fcal-project/configs/qwen.example.toml
```

- `--devices 0,2` 只使用进程可见的 0、2 号 GPU。若设置了 `CUDA_VISIBLE_DEVICES`，编号以环境变量筛选后的顺序为准。例如 `CUDA_VISIBLE_DEVICES=2,3 ./fcal-project/run.sh` 会自动使用可见列表中的两张卡。显式指定的卡若不可用，实验会报错退出。
- `--stages 1` 运行单阶段闭环。`--capacity` 分别运行秩 32、64、128 的单专家和双专家预实验，结果汇总在 `capacity.json`。
- `--output <目录>` 指定尚不存在的输出路径。`--rank` 和 `--seed` 可覆盖普通实验的秩和随机种子。
- 主实验退出码 `0` 表示所有请求阶段通过验收，`2` 表示修正次数耗尽后回退，`1` 表示运行出错。回退会保留上一个验收版本并结束实验。

## 接入本地模型和私有任务

复制并修改 [配置示例](configs/qwen.example.toml)。路径相对于配置文件所在目录。基础模型和四个专家应为五个独立的 Hugging Face Qwen2 或 Qwen3 完整 checkpoint 目录，每个目录提供同架构模型和相同的 tokenizer。配置中的 `devices = "auto"` 可改为 `devices = "0,2"`，命令行的 `--devices` 优先。现有配置里的单卡写法 `device = "cuda:0"` 仍可使用。可通过 `FCAL_CONDA_ENV` 指定环境名，通过 `FCAL_TORCH_BACKEND` 选择 CUDA 构建版本 `cu126`、`cu128` 或 `cu129`。

每个任务提供独立的训练和验证 JSONL。每行表示一棵确定性的交互树。中间节点提供 `observation` 和合法的 `actions`。动作键应编码成一个非特殊 token，可以包含前导空格。选择动作后，下一条观测追加到当前轨迹。终点的 `reward` 取值为 0 到 1，`success` 是布尔值。这是一行两步任务样例：

```json
{"observation":"选择路线","actions":{" A":{"observation":"确认是否提交","actions":{" Y":{"reward":1,"success":true}," N":{"reward":0.5,"success":false}}}," B":{"reward":0,"success":false}}}
```

动作标签需以实际 tokenizer 编码结果为准。各客户端使用自己的训练集生成轨迹，使用自己的验证集评估候选模型。运行器在同一进程内模拟服务器和客户端，通信统计按实际序列化的 LoRA A/B 与 JSON 元数据字节计量。

## 实验产物

- `global-performance.csv` 汇总各已验收阶段的任务成功率和奖励。
- `settings.json` 记录所选及跳过的 GPU、DDP 进程与设备的映射、单卡和总批量。
- `report.json` 记录 DDP 进程数、候选版本、任务阈值和遗忘量、修正、CAPB 冲突统计、逻辑联邦通信量和本地增强结果。
- `server/stage-*.safetensors` 保存已验收的 Global LoRA，配套 JSON 记录版本和适配器配置。
- `clients/<任务>/local-stage-*.json` 记录专家增强指标。只有通过本地验证的 Local LoRA 才会保存于对应客户端目录。
