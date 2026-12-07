import os
import platform
import subprocess
import time
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1, no_relu: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.no_relu = no_relu
        self.down = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out)) + self.down(x)
        return out if self.no_relu else F.relu(out, inplace=True)


class Bottleneck(nn.Module):
    expansion = 2

    def __init__(self, in_c: int, planes: int, stride: int = 1, no_relu: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.no_relu = no_relu
        self.down = (
            nn.Sequential(
                nn.Conv2d(in_c, planes * self.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )
            if stride != 1 or in_c != planes * self.expansion
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        out = self.bn3(self.conv3(out)) + self.down(x)
        return out if self.no_relu else F.relu(out, inplace=True)


class PagFM(nn.Module):
    def __init__(self, in_c: int, mid_c: int):
        super().__init__()
        self.f_p = nn.Sequential(nn.Conv2d(in_c, mid_c, 1, bias=False), nn.BatchNorm2d(mid_c))
        self.f_i = nn.Sequential(nn.Conv2d(in_c, mid_c, 1, bias=False), nn.BatchNorm2d(mid_c))

    def forward(self, x_p: torch.Tensor, x_i: torch.Tensor) -> torch.Tensor:
        sz = x_p.shape[2:]
        i_up = F.interpolate(x_i, size=sz, mode="bilinear", align_corners=False)
        sim = torch.sigmoid(torch.sum(self.f_p(x_p) * F.interpolate(self.f_i(x_i), size=sz, mode="bilinear", align_corners=False), dim=1, keepdim=True))
        return sim * i_up + (1.0 - sim) * x_p


class PAPPM(nn.Module):
    def __init__(self, in_c: int, branch_c: int, out_c: int):
        super().__init__()
        self.scale0 = nn.Sequential(nn.BatchNorm2d(in_c), nn.ReLU(inplace=True), nn.Conv2d(in_c, branch_c, 1, bias=False))
        self.scale1 = nn.Sequential(nn.AvgPool2d(5, stride=2, padding=2), nn.BatchNorm2d(in_c), nn.ReLU(inplace=True), nn.Conv2d(in_c, branch_c, 1, bias=False))
        self.scale2 = nn.Sequential(nn.AvgPool2d(9, stride=4, padding=4), nn.BatchNorm2d(in_c), nn.ReLU(inplace=True), nn.Conv2d(in_c, branch_c, 1, bias=False))
        self.scale3 = nn.Sequential(nn.AvgPool2d(17, stride=8, padding=8), nn.BatchNorm2d(in_c), nn.ReLU(inplace=True), nn.Conv2d(in_c, branch_c, 1, bias=False))
        self.process1 = nn.Sequential(nn.BatchNorm2d(branch_c), nn.ReLU(inplace=True), nn.Conv2d(branch_c, branch_c, 3, padding=1, bias=False))
        self.process2 = nn.Sequential(nn.BatchNorm2d(branch_c), nn.ReLU(inplace=True), nn.Conv2d(branch_c, branch_c, 3, padding=1, bias=False))
        self.process3 = nn.Sequential(nn.BatchNorm2d(branch_c), nn.ReLU(inplace=True), nn.Conv2d(branch_c, branch_c, 3, padding=1, bias=False))
        self.compression = nn.Sequential(nn.BatchNorm2d(branch_c * 4), nn.ReLU(inplace=True), nn.Conv2d(branch_c * 4, out_c, 1, bias=False))
        self.shortcut = nn.Sequential(nn.BatchNorm2d(in_c), nn.ReLU(inplace=True), nn.Conv2d(in_c, out_c, 1, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sz = x.shape[2:]
        x0 = self.scale0(x)
        x1 = self.process1(F.interpolate(self.scale1(x), size=sz, mode="bilinear", align_corners=False) + x0)
        x2 = self.process2(F.interpolate(self.scale2(x), size=sz, mode="bilinear", align_corners=False) + x0)
        x3 = self.process3(F.interpolate(self.scale3(x), size=sz, mode="bilinear", align_corners=False) + x0)
        return self.compression(torch.cat([x0, x1, x2, x3], dim=1)) + self.shortcut(x)


class Bag(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv = nn.Sequential(nn.BatchNorm2d(in_c), nn.ReLU(inplace=True), nn.Conv2d(in_c, out_c, 3, padding=1, bias=False))

    def forward(self, p: torch.Tensor, i: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        edge = torch.sigmoid(d)
        return self.conv(edge * p + (1.0 - edge) * i)


class PIDNetSExact(nn.Module):
    """Exact ~7.6M-parameter PIDNet-S architecture (deploy graph: aux and boundary heads stripped)."""

    def __init__(self, num_classes: int = 3, planes: int = 32, ppm_planes: int = 96, head_planes: int = 128):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, planes, 3, stride=2, padding=1),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes, planes, 3, stride=2, padding=1),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(BasicBlock(planes, planes), BasicBlock(planes, planes))
        self.layer2 = nn.Sequential(BasicBlock(planes, planes * 2, stride=2), BasicBlock(planes * 2, planes * 2))

        self.layer3 = nn.Sequential(BasicBlock(planes * 2, planes * 4, stride=2), BasicBlock(planes * 4, planes * 4), BasicBlock(planes * 4, planes * 4))
        self.layer4 = nn.Sequential(BasicBlock(planes * 4, planes * 8, stride=2), BasicBlock(planes * 8, planes * 8), BasicBlock(planes * 8, planes * 8))
        self.layer5 = nn.Sequential(Bottleneck(planes * 8, planes * 8, stride=2), Bottleneck(planes * 16, planes * 8, no_relu=True))

        self.layer3_p = nn.Sequential(BasicBlock(planes * 2, planes * 2), BasicBlock(planes * 2, planes * 2))
        self.layer4_p = nn.Sequential(BasicBlock(planes * 2, planes * 2), BasicBlock(planes * 2, planes * 2))
        self.layer5_p = Bottleneck(planes * 2, planes * 2, no_relu=True)

        self.layer3_d = BasicBlock(planes * 2, planes)
        self.layer4_d = Bottleneck(planes, planes)
        self.layer5_d = Bottleneck(planes * 2, planes * 2, no_relu=True)

        self.compression3 = nn.Sequential(nn.Conv2d(planes * 4, planes * 2, 1, bias=False), nn.BatchNorm2d(planes * 2))
        self.compression4 = nn.Sequential(nn.Conv2d(planes * 8, planes * 2, 1, bias=False), nn.BatchNorm2d(planes * 2))
        self.diff3 = nn.Sequential(nn.Conv2d(planes * 4, planes, 3, padding=1, bias=False), nn.BatchNorm2d(planes))
        self.diff4 = nn.Sequential(nn.Conv2d(planes * 8, planes * 2, 3, padding=1, bias=False), nn.BatchNorm2d(planes * 2))

        self.pag3 = PagFM(planes * 2, planes)
        self.pag4 = PagFM(planes * 2, planes)
        self.spp = PAPPM(planes * 16, ppm_planes, planes * 4)
        self.dfm = Bag(planes * 4, planes * 4)

        self.final_layer = nn.Sequential(
            nn.BatchNorm2d(planes * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes * 4, head_planes, 3, padding=1, bias=False),
            nn.BatchNorm2d(head_planes),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_planes, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        x = self.layer2(self.layer1(self.conv1(x)))  # 1/8
        sz = x.shape[2:]

        x_p = self.layer3_p(x)
        x_d = self.layer3_d(x)
        x_i = self.layer3(x)  # 1/16

        x_p = self.pag3(x_p, self.compression3(x_i))
        x_d = x_d + F.interpolate(self.diff3(x_i), size=sz, mode="bilinear", align_corners=False)

        x_p = self.layer4_p(F.relu(x_p, inplace=True))
        x_d = self.layer4_d(F.relu(x_d, inplace=True))
        x_i = self.layer4(x_i)  # 1/32

        x_p = self.pag4(x_p, self.compression4(x_i))
        x_d = x_d + F.interpolate(self.diff4(x_i), size=sz, mode="bilinear", align_corners=False)

        x_p = self.layer5_p(F.relu(x_p, inplace=True))
        x_d = self.layer5_d(F.relu(x_d, inplace=True))
        x_i = F.interpolate(self.spp(self.layer5(x_i)), size=sz, mode="bilinear", align_corners=False)

        out = self.final_layer(self.dfm(x_p, x_i, x_d))
        return F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)


class DummyCalibReader(CalibrationDataReader):
    def __init__(self, shape: tuple[int, int, int, int], num_batches: int = 16):
        rng = np.random.default_rng(42)
        self.data = [{"input": rng.standard_normal(shape).astype(np.float32)} for _ in range(num_batches)]
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.data):
            return None
        batch = self.data[self.idx]
        self.idx += 1
        return batch


def inspect_cpu() -> int:
    print("=== 1. Laptop CPU & ISA Verification ===")
    model_name = platform.processor()
    flags = set()
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if "Model name:" in line:
                model_name = line.split(":", 1)[1].strip()
            if "Flags:" in line:
                for f in line.split(":", 1)[1].split():
                    if f in {"avx2", "avx512f", "avx512_vnni"}:
                        flags.add(f)
    except Exception:
        pass
    phys_cores = psutil.cpu_count(logical=False) or 4
    ram_gb = psutil.virtual_memory().total / (1024**3)
    print(f"  CPU Model: {model_name}")
    print(f"  Physical Cores: {phys_cores} | Logical Threads: {psutil.cpu_count(logical=True)} | RAM: {ram_gb:.1f} GB")
    print(f"  SIMD Vector Flags: {sorted(flags) if flags else 'none detected'}")
    return phys_cores


def benchmark_onnx(onnx_path: str, shape: tuple[int, int, int, int], threads: int, warmup: int = 30, runs: int = 200):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    x = np.random.randn(*shape).astype(np.float32)

    for _ in range(warmup):
        sess.run(None, {"input": x})

    latencies_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "fps_mean": round(float(1000.0 / np.mean(arr)), 1),
    }


def main() -> None:
    phys_cores = inspect_cpu()
    os.makedirs("runs/p1_laptop_speed", exist_ok=True)
    model = PIDNetSExact(num_classes=3).eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== 2. Exact PIDNet-S Benchmark ({params_m:.2f}M params, threads={phys_cores}) ===")

    for w, h in [(768, 448), (640, 352)]:
        shape = (1, 3, h, w)
        raw_fp32 = f"runs/p1_laptop_speed/pidnet_s_exact_{w}x{h}_raw.onnx"
        prep_fp32 = f"runs/p1_laptop_speed/pidnet_s_exact_{w}x{h}_prep.onnx"
        int8_qop = f"runs/p1_laptop_speed/pidnet_s_exact_{w}x{h}_int8_qop.onnx"

        torch.onnx.export(
            model,
            torch.randn(*shape),
            raw_fp32,
            opset_version=17,
            dynamo=False,
            input_names=["input"],
            output_names=["logits"],
            do_constant_folding=True,
        )
        quant_pre_process(raw_fp32, prep_fp32)
        quantize_static(
            model_input=prep_fp32,
            model_output=int8_qop,
            calibration_data_reader=DummyCalibReader(shape, num_batches=16),
            quant_format=QuantFormat.QOperator,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )

        fp32_stats = benchmark_onnx(prep_fp32, shape, threads=phys_cores)
        int8_stats = benchmark_onnx(int8_qop, shape, threads=phys_cores)
        print(f"\n  {w}x{h} -> FP32:          {fp32_stats}")
        print(f"  {w}x{h} -> INT8 (QOp):    {int8_stats}")


if __name__ == "__main__":
    main()
