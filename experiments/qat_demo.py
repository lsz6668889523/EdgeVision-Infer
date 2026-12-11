"""
Day 99 (D1) - Step 2: PyTorch Eager Mode QAT 最小可运行实战

实验设计：
1. 训练一个 8 分类 TinyCNN（FP32），并对 conv1/bn1 与 conv2 做“数学等价的通道缩放变换”
   （FP32 输出 100% 不变，但模仿真实深层网络中单个通道激活值极端偏大的现象）。
2. 直接做 Static PTQ（per-tensor 激活量化）：单通道离群范围会把其余通道压扁 -> 精度雪崩。
3. 补全下面 5 个 TODO 完成 QAT（FakeQuant + STE + BN Folding + Freeze + Convert），
   观察 QAT 如何挽回精度，并对比 FP32 / Static PTQ / QAT INT8 的精度与模型体积。

运行命令（在 WSL2 中）：
  /home/lu/miniconda3/envs/edgellm/bin/python experiments/qat_demo.py
"""

import copy
import io
import warnings
import torch
import torch.nn as nn
import torch.ao.quantization as tq
import torch.ao.nn.intrinsic.qat as nniqat

# PyTorch 2.x 正在将 torch.ao.quantization 迁移至 torchao，这里屏蔽旧 API 弃用提示保持输出整洁
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def make_synthetic_dataset(n_samples: int = 2400, seed: int = 42):
    """生成 8 类 16x16x3 合成图像（无需联网下载数据集，几秒跑完）。"""
    g = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    n_classes = 8
    per_class = n_samples // n_classes
    grid = torch.linspace(-1.0, 1.0, 16)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    #按类别生成正弦条纹与噪声
    angles = [i * (3.1415926 / n_classes) for i in range(n_classes)]
    for c, theta in enumerate(angles):
        proj = xx * torch.cos(torch.tensor(theta)) + yy * torch.sin(torch.tensor(theta))
        freq = 3.5 if c % 2 == 0 else 5.5
        pat = torch.sin(freq * proj)
        base = pat.unsqueeze(0).repeat(per_class, 1, 1)

        noise = 1.05 * torch.randn((per_class, 3, 16, 16), generator=g)
        img = torch.stack([base * 0.5, base * 0.5, base * 0.5], dim=1) + noise
        xs.append(img)
        ys.append(torch.full((per_class,), c, dtype=torch.long))

    X = torch.cat(xs, dim=0)
    y = torch.cat(ys, dim=0)
    perm = torch.randperm(len(X), generator=g)
    return X[perm], y[perm]


class TinyCNN(nn.Module):
    def __init__(self, num_classes: int = 8):
        super().__init__()
        # =====================================================================
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()
        # TODO 1 (A): 定义量化入口与出口埋桩 self.quant 和 self.dequant
        # 提示：使用 tq.QuantStub() 和 tq.DeQuantStub()
        # =====================================================================
        # raise NotImplementedError("请完成 TODO 1 (A): 定义 QuantStub 和 DeQuantStub")

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU(inplace=False)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU(inplace=False)

        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(32)
        self.relu3 = nn.ReLU(inplace=False)

        self.pool = nn.AvgPool2d(kernel_size=4)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # =====================================================================
        x = self.quant(x)
        # TODO 1 (B): 在前向首尾调用 self.quant(x) 和 self.dequant(x)
        # =====================================================================
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.dequant(x)
        return x


def model_size_kb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1024.0


@torch.no_grad()
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor):
    model.eval()
    logits = model(X)
    acc = (logits.argmax(dim=1) == y).float().mean().item() * 100.0
    return acc, logits


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()


def inject_equivalent_channel_skew(model: nn.Module, scale_factor: float = 300.0):
    """对 ReLU 后的激活做等价缩放：bn1 通道 0 放大 scale_factor 倍，conv2 输入通道 0 缩小同倍数。
    - FP32 前向输出 100% 等价不变；
    - 但 per-tensor 激活量化会被通道 0 的超大动态范围撑爆（这就是 SmoothQuant / QAT 要解决的典型痛点）。
    """
    with torch.no_grad():
        model.bn1.weight[0] *= scale_factor
        model.bn1.bias[0] *= scale_factor
        model.conv2.weight[:, 0, :, :] /= scale_factor


def train_epochs(model, X, y, epochs=12, lr=8e-3, batch_size=64, freeze_after=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train()
        if freeze_after is not None and ep >= freeze_after:
            # =================================================================
            # TODO 4: 微调后半段冻结 Observer（固定 scale/zp）并冻结 BN 统计量
            # 提示：对 model 调用 .apply(...)，传入 tq.disable_observer 与 nniqat.freeze_bn_stats
            model.apply(tq.disable_observer)
            model.apply(nniqat.freeze_bn_stats)
            # =================================================================
            # raise NotImplementedError("请完成 TODO 4: 冻结 Observer 和 BN 统计量")

        for i in range(0, len(X), batch_size):
            xb, yb = X[i : i + batch_size], y[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()


def run_static_ptq(fp32_model: nn.Module, X_cal: torch.Tensor) -> nn.Module:
    """已写好的 Static PTQ 对照组（MinMax 校准），用于与你实现的 QAT 做对比。"""
    ptq_model = copy.deepcopy(fp32_model).cpu().eval()
    tq.fuse_modules(
        ptq_model,
        [["conv1", "bn1", "relu1"], ["conv2", "bn2", "relu2"], ["conv3", "bn3", "relu3"]],
        inplace=True,
    )
    ptq_model.qconfig = tq.QConfig(
        activation=tq.MinMaxObserver.with_args(dtype=torch.quint8, qscheme=torch.per_tensor_affine),
        weight=tq.default_per_channel_weight_observer,
    )
    tq.prepare(ptq_model, inplace=True)
    with torch.no_grad():
        ptq_model(X_cal)
    tq.convert(ptq_model, inplace=True)
    return ptq_model


def run_qat(fp32_model: nn.Module, X_train: torch.Tensor, y_train: torch.Tensor) -> nn.Module:
    """请在这里完成 QAT 核心流程（TODO 2、3、5，以及上方循环中的 TODO 4）。"""
    qat_model = copy.deepcopy(fp32_model)
    fuse_list = [
        ["conv1", "bn1", "relu1"],
        ["conv2", "bn2", "relu2"],
        ["conv3", "bn3", "relu3"],
    ]

    # =========================================================================
    
    # TODO 2: 切到 train() 模式，调用 tq.fuse_modules_qat 对 fuse_list 做 QAT 伪融合
    # 注意：与 PTQ 不同，fuse_modules_qat 必须在 train() 模式下调用！
    qat_model.train()
    tq.fuse_modules_qat(qat_model,fuse_list,inplace=True)
    # =========================================================================
    # raise NotImplementedError("请完成 TODO 2: QAT 模式融合 Conv+BN+ReLU")

    # =========================================================================
    # TODO 3: 配置 x86 QAT qconfig 并调用 tq.prepare_qat 插入 FakeQuant 节点
    # 提示：qat_model.qconfig = tq.get_default_qat_qconfig("x86")
    #       tq.prepare_qat(qat_model, inplace=True)
    qat_model.qconfig = tq.get_default_qat_qconfig("x86")
    tq.prepare_qat(qat_model,inplace=True)
    # =========================================================================
    # raise NotImplementedError("请完成 TODO 3: 设置 qconfig 并 prepare_qat")

    print("=== [检查点 1] prepare_qat 后的 conv1（观察 ConvBnReLU2d 与 FakeQuantize）===")
    print(qat_model.conv1)

    # QAT 微调 10 个 epoch，第 6 个 epoch 起冻结 Observer 与 BN 统计量（触发 TODO 4）
    train_epochs(qat_model, X_train, y_train, epochs=10, lr=5e-3, freeze_after=6)

    # =========================================================================
    # TODO 5: 切到 .cpu().eval()，调用 tq.convert(qat_model, inplace=True) 转成真 INT8 模型
    qat_model.cpu().eval()
    tq.convert(qat_model,inplace=True)
    # =========================================================================
    # raise NotImplementedError("请完成 TODO 5: 切 cpu().eval() 并 convert 转成真 INT8")

    print("\n=== [检查点 2] convert 后的 conv1（观察 QuantizedConvReLU2d 与 scale/zp）===")
    print(qat_model.conv1)
    print(f"conv1 输出量化参数 -> scale={qat_model.conv1.scale:.6f}, zero_point={qat_model.conv1.zero_point}")
    return qat_model


def main():
    torch.manual_seed(0)
    torch.backends.quantized.engine = "x86"

    X_all, y_all = make_synthetic_dataset(2400, seed=42)
    X_train, y_train = X_all[:1600], y_all[:1600]
    X_cal = X_all[1600:1800]
    X_val, y_val = X_all[1800:], y_all[1800:]

    print("1/3 正在训练 FP32 Baseline...")
    fp32_model = TinyCNN(num_classes=8)
    train_epochs(fp32_model, X_train, y_train, epochs=12, lr=8e-3)
    inject_equivalent_channel_skew(fp32_model, scale_factor=300.0)
    fp32_acc, ref_logits = evaluate(fp32_model, X_val, y_val)

    print("2/3 正在运行 Static PTQ 对照组...")
    ptq_model = run_static_ptq(fp32_model, X_cal)
    ptq_acc, ptq_logits = evaluate(ptq_model, X_val, y_val)

    print("3/3 正在运行你实现的 QAT 流程...")
    qat_model = run_qat(fp32_model, X_train, y_train)
    qat_acc, qat_logits = evaluate(qat_model, X_val, y_val)

    print("\n=== 最终对比（FP32 vs Static PTQ vs QAT INT8）===")
    print(f"{'Model':<12} | {'Val Acc (%)':>11} | {'CosSim':>8} | {'Size (KB)':>10}")
    print("-" * 52)
    print(f"{'FP32':<12} | {fp32_acc:>11.2f} | {1.0:>8.4f} | {model_size_kb(fp32_model):>10.2f}")
    print(f"{'Static PTQ':<12} | {ptq_acc:>11.2f} | {cosine_sim(ptq_logits, ref_logits):>8.4f} | {model_size_kb(ptq_model):>10.2f}")
    print(f"{'QAT INT8':<12} | {qat_acc:>11.2f} | {cosine_sim(qat_logits, ref_logits):>8.4f} | {model_size_kb(qat_model):>10.2f}")


if __name__ == "__main__":
    main()
