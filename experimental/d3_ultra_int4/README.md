# d3-ultra-INT4 第 1 步：INT4 解包与单层格式

本目录只做第 1 步。它不注册生产 Linear，不改 `W4A16` MoE / `W8A16` Linear 的加载路径，不做张量并行，不做融合层，也不进入整网或 `prefix_bidir`。

CPU 上的数值对照通过，不能写成 NPU 验收通过。本机没有 Ascend 设备，NPU 入口状态是 `skipped`。

## 核对过的 checkpoint

- 仓库：`vllm-sr/d3-ultra-INT4`
- 修订：`e38699a582c7538322cf975fe3ea9360811c2774`
- `config.json` 的 `quantization_config`：`quant_method=compressed-tensors`，`format=pack-quantized`，`version=0.19.0`，`quantization_status=compressed`
- `group_0.weights`：`type=int`，`num_bits=4`，`strategy=group`，`group_size=32`，`symmetric=false`，`dynamic=false`
- `input_activations` 与 `output_activations` 都是 null。激活保持模型 `dtype=bfloat16`，这是 W4A16，不是 W4A8
- `scale_dtype` 与 `zp_dtype` 在 config 里是 null。null 不是对称量化。safetensors 头里 scale 是 BF16，zero-point 是打包后的 I32
- 这不是 AWQ/GPTQ 的制作流程，也不是它们的加载格式

`model.safetensors` 约 17.58 GB。只读了 8 字节长度、298824 字节 JSON 头，以及 192 字节权重切片。没有下载整模或整片。

层 0 的 `weight_shape`（int64，`[N, K]`）：

| 参数 | shape |
| --- | --- |
| `linear_attn.in_proj_qkv` | `[10240, 5120]` |
| `linear_attn.in_proj_z` | `[6144, 5120]` |
| `linear_attn.out_proj` | `[5120, 6144]` |
| `mlp.down_proj` | `[5120, 17408]` |
| `mlp.gate_proj` / `up_proj` | `[17408, 5120]` |

`down_proj` 与 config 一致：`hidden_size=5120`，`intermediate_size=17408`。磁盘形状：

- `weight_packed`：I32 `[5120, 2176]`，沿 K 打包，`17408 / 8 = 2176`
- `weight_zero_point`：I32 `[640, 544]`，沿 N 打包，`ceil(5120 / 8)=640`，`17408 / 32=544`
- `weight_scale`：BF16 `[5120, 544]`

头计数：2383 个张量，其中 packed / zero-point / scale / shape 各 400 个。

## 与 W4A16 MoE、W8A16 Linear 的差异

仓库里的 `AscendW4A16FusedMoEMethod` 面向 MoE，对称量化时自己填全 0 offset，再走 `npu_grouped_matmul`。本 checkpoint 是普通 Linear 的非对称 group zero-point，zero-point 沿输出维打包，不能把那条 MoE 路径当成加载格式。

`AscendW8A16LinearMethod` 使用 int8 per-channel，`npu_weight_quant_batchmatmul` 不传 `antiquant_group_size`。INT4 group32 要把权重转成 `(K, N)` 后按 N 打成 int32，scale/offset 为 `(K/32, N)`，并传入 `antiquant_group_size=32`。

4 bit 时，compressed-tensors 0.19.0 的密集位流和仓库里旧的按 8 个 nibble 交错解包，在数值上一致。5 bit 会跨 int32 边界，旧循环不能代表 0.19.0。本实现按 0.19.0 的位流来写，测试直接调用官方 `pack_to_int32` / `unpack_from_int32` / `dequantize`，不用自己的打包结果反过来证明自己。

## 数值定义

官方反量化：

```text
weight_bf16 = (q - zero_point) * scale
```

`q` 和 `zero_point` 都是有符号整数，范围 `[-8, 7]`。先转成 scale 的 BF16，再做减法和乘法。group `g` 只作用于列 `[32g, 32g+32)`。

checkpoint 打包前会做 `unsigned = signed + 8`，所以 `-1` 的低 nibble 是 `0x7`。

Ascend `npu_weight_quant_batchmatmul` 的公开公式是：

```text
ANTIQUANT(weight) = (weight + antiquant_offset) * antiquant_scale
```

因此 `antiquant_offset = -zero_point`。NPU 的 int4 按二进制补码打包，`-1` 的 nibble 是 `0xF`。转换必须先按 compressed-tensors 解开，再按补码沿 N 重打包。不能把 checkpoint 的 int32 原样交给 NPU。

910B（Atlas A2）上，group32 走 ND。公开约束里 per-group 的 `antiquant_group_size` 要落在 `[32, K-1]` 且是 32 的倍数。A2 上 FRACTAL_NZ 的 per-group INT4 还要求 group 为 64 或 128，并且只在图模式可用，所以 group32 不走 NZ。

不整齐 shape：

- K 不是 group 的整数倍：反量化和 NPU 转换都拒绝，不补一组
- N 不是 8 的倍数：NPU 转换拒绝，不补输出通道
- `K=32` 且 `group=32`：group 不在 `[32, K-1]` 内，拒绝
- compressed-tensors 容器内部会把不足一个 int32 的尾部补 0，解包时按 `weight_shape` 裁掉。`K=36` 的官方 pack/unpack 已对照通过

## 真实权重验证到哪一步

已用公开切片核对 `language_model.layers.0.mlp.down_proj` 第 0 行、K 的前 64 列（正好两组）：

- 官方 unpack 与本实现一致，64 个有符号值都在 `[-8, 7]`，实测最小 `-8`、最大 `7`
- group0 / group1 的 zero-point 分别是 `-1` 和 `-2`
- 对应 BF16 scale 约为 `0.00141144` 和 `0.00166321`
- 这 64 个数的 BF16 反量化与官方 `dequantize` 逐值相等，组边界没有串组

没有验证整行、整层、整模，也没有和未量化 BF16 原模型比较。原模型不在这个 checkpoint 里。

## CPU 测试

合成数据在报告里标成 `synthetic`。命令：

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r experimental/d3_ultra_int4/requirements-cpu.txt
python -m experimental.d3_ultra_int4
```

本机结果：8 项测试通过。记录到的 BF16 舍入：

- 同一组整数做 BF16 反量化，相对 fp32 `(q-zp)*scale` 的最大绝对误差 `0.0009765625`
- 合成单层 `M=5,N=16,K=64`：BF16 线性层相对 fp32 反量化线性层的最大绝对误差 `0.003551483154296875`
- 本实现的 BF16 权重与官方 `dequantize` 逐值相等。单层对照的是这份 BF16 权重，不是 fp32，也不是原始 BF16 模型

## NPU 入口

```bash
python -m experimental.d3_ultra_int4.npu_entry --accept \
  --output /tmp/d3-ultra-int4-npu-acceptance.json
```

目标机器：昇腾 910B2，CANN 9.2，torch 2.10，以及与该 CANN 匹配的 torch_npu。脚本在 `torch_npu` 不可导入或 `torch.npu.is_available()` 为假时打印 `skipped` 并退出 0。它不会用 CPU matmul 冒充这次调用。

有 NPU 时，脚本用合成 INT4 权重调用 `npu_convert_weight_to_int4pack` 和 `npu_weight_quant_batchmatmul`，对照同一份 INT4 反量化后的 BF16 `F.linear`。阈值是 `rtol=1e-2`、`atol=1e-2`，同时写出最大绝对误差和相对误差。这个阈值尚未在 910B2 上跑过，不能事先当成已验收。

本进程实测：`torch==2.10.0+cpu`，没有 `torch_npu`，没有 `npu-smi`，没有 `/usr/local/Ascend`，`cuda` 也不可用。状态 `skipped`，`npu_verified=false`。
