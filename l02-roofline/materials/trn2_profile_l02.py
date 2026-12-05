"""第 2 讲：对两个矩阵乘形状采 Neuron 设备 profile（M=1 与 M=4096，K=N=4096），看引擎忙闲和 HBM 读量。
用法：NEURON_RT_INSPECT_ENABLE=1 NEURON_RT_INSPECT_DEVICE_PROFILE=1 NEURON_RT_INSPECT_OUTPUT_DIR=~/l02/prof NEURON_RT_VISIBLE_CORES=0 python trn2_profile_l02.py
"""
import torch, torch_neuronx  # noqa: F401
for M in (1, 4096):
    w = (torch.randn(4096, 4096, dtype=torch.bfloat16) / 64).to("neuron")
    x = torch.randn(M, 4096, dtype=torch.bfloat16).to("neuron")
    f = torch.compile(lambda a, b: a @ b, backend="neuron", dynamic=False)
    for _ in range(3):
        f(x, w)
    torch.neuron.synchronize()
