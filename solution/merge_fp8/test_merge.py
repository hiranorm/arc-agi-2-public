#!/usr/bin/env python3
"""exp157 の焼き込みの CPU テスト（合成データ）。 ~/exp157_merge_tmp/venv/bin/python experiments/exp157/test_merge.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import merge_lora_fp8 as M  # noqa: E402

torch.manual_seed(0)
out, inn = 300, 260                        # 128 で割り切れない形（端のブロック）
w_bf = (torch.randn(out, inn) * 0.02).to(torch.bfloat16)
# 公式の作り方の模型: block の amax / 448 を BF16 にした scale で量子化
bo, bi = -(-out // 128), -(-inn // 128)
wp = torch.nn.functional.pad(w_bf.float(), (0, bi * 128 - inn, 0, bo * 128 - out)).view(bo, 128, bi, 128)
s32 = wp.abs().amax(dim=(1, 3)) / 448.0
s_off = s32.to(torch.bfloat16)
q_off = M.quant_with_scale(w_bf.float(), s32)              # 公式の作り方: float32 の scale で割り、保存は BF16
assert torch.equal(M.block_scale32(w_bf.float()), s32)

# 1) ΔW = 0 → 公式と完全一致・flip 0
A0, B0 = torch.zeros(16, inn), torch.zeros(out, 16)
q1, st = M.merge_tensor(w_bf, q_off, s_off, A0, B0, 2.0)
assert st["g1_exact"] == 1.0 and st["flip"] == 0.0 and st["scale_eq"] == 1.0, st
assert torch.equal(q1.view(torch.uint8), q_off.view(torch.uint8))

# 2) 小さい ΔW（刻みより 1〜2 桁小さい）: 平均で残る（retention ~1）・flip は少数
A, B = torch.randn(16, inn) * 0.0025, torch.randn(out, 16) * 0.0025   # ΔW の rms ~5e-5（実物 2.9〜5.5e-5）
q1, st = M.merge_tensor(w_bf, q_off, s_off, A, B, 2.0)
assert st["g1_exact"] == 1.0 and 0 < st["flip"] < 0.5, st
assert 0.5 < st["retention"] < 1.5, st
# 3) FP8 に直接足す経路（比較用）: ΔW が刻みより小さいと消える
dq_off = M.dequant(q_off, s_off)
q_direct = M.quant_with_scale(dq_off + 2.0 * (B @ A), s32)
flip_direct = float((q_direct.view(torch.uint8) != q_off.view(torch.uint8)).float().mean())
assert flip_direct < st["flip"], (flip_direct, st["flip"])
# 4) dequant の向き = w8 × scale（量子化の誤差が刻みの半分以内）
err = (M.dequant(q_off, s_off) - w_bf.float()).abs().max()
assert err < float(s_off.float().max()) * 32, err
print("all ok", {k: round(v, 4) for k, v in st.items()}, "flip_direct", round(flip_direct, 4))
