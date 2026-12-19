#!/usr/bin/env python3
"""
End-to-end demo: handwritten-digit classifier running on the NanoTPU RTL.

  1. train a 64-32-10 MLP in float (numpy, Adam) on the scikit-learn 8x8 digits
  2. post-training INT8 quantisation (symmetric, per-tensor; INT32 bias;
     fixed-point requantisation multiplier/shift per layer)
  3. compile the whole test set (360 images) into ONE NanoTPU program
  4. simulate the RTL, compare every output byte against the golden model and
     report float / INT8-model / RTL accuracy and hardware cycle counts
"""
import os
import sys
import json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from nanotpu.config import TPUConfig                                         # noqa: E402
from nanotpu.compiler import (DenseLayer, compile_mlp, quantize_multiplier,  # noqa: E402
                              model_from_image, unpack_act, ceil_div)
import gen_tests                                                             # noqa: E402
from run_regression import compile_tb, run_test                             # noqa: E402


def load_data(seed=0):
    from sklearn.datasets import load_digits
    d = load_digits()
    X, y = d.data.astype(np.float32), d.target
    idx = np.random.default_rng(seed).permutation(len(y))
    te, tr = idx[:360], idx[360:]
    return X[tr], y[tr], X[te], y[te]


def train(Xtr, ytr, hidden=32, epochs=400, lr=3e-3, seed=0):
    rng = np.random.default_rng(seed)
    Xn = Xtr / 16.0
    W1 = rng.normal(0, np.sqrt(2 / 64), (64, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, 10)); b2 = np.zeros(10)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    Y = np.eye(10)[ytr]
    for t in range(1, epochs + 1):
        h = np.maximum(Xn @ W1 + b1, 0)
        z = h @ W2 + b2
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        dz = (p - Y) / len(Y)
        gW2 = h.T @ dz; gb2 = dz.sum(0)
        dh = dz @ W2.T * (h > 0)
        gW1 = Xn.T @ dh; gb1 = dh.sum(0)
        for i, g in enumerate([gW1 + 1e-4 * W1, gb1, gW2 + 1e-4 * W2, gb2]):
            m[i] = .9 * m[i] + .1 * g; v[i] = .999 * v[i] + .001 * g * g
            params[i] -= lr * (m[i] / (1 - .9 ** t)) / (np.sqrt(v[i] / (1 - .999 ** t)) + 1e-8)
    # fold the /16 input normalisation into W1
    return params[0] / 16.0, params[1], params[2], params[3]


def float_predict(X, W1, b1, W2, b2):
    return (np.maximum(X @ W1 + b1, 0) @ W2 + b2).argmax(1)


def quantise(Xcal, W1, b1, W2, b2):
    s_x = 16.0 / 127                      # pixel range 0..16
    s_w1 = np.abs(W1).max() / 127
    h = np.maximum(Xcal @ W1 + b1, 0)
    s_h = np.percentile(h, 99.9) / 127
    s_w2 = np.abs(W2).max() / 127
    z = h @ W2 + b2
    s_o = np.abs(z).max() / 127
    m1, sh1 = quantize_multiplier(s_x * s_w1 / s_h)
    m2, sh2 = quantize_multiplier(s_h * s_w2 / s_o)
    L1 = DenseLayer(np.clip(np.round(W1 / s_w1), -127, 127).astype(np.int8),
                    np.round(b1 / (s_x * s_w1)).astype(np.int64), m1, sh1, True)
    L2 = DenseLayer(np.clip(np.round(W2 / s_w2), -127, 127).astype(np.int8),
                    np.round(b2 / (s_h * s_w2)).astype(np.int64), m2, sh2, False)
    return s_x, [L1, L2], dict(s_x=s_x, s_w1=s_w1, s_h=s_h, s_w2=s_w2, s_o=s_o,
                               mult1=m1, shift1=sh1, mult2=m2, shift2=sh2)


def main():
    Xtr, ytr, Xte, yte = load_data()
    W1, b1, W2, b2 = train(Xtr, ytr)
    acc_float = (float_predict(Xte, W1, b1, W2, b2) == yte).mean()
    s_x, layers, qinfo = quantise(Xtr, W1, b1, W2, b2)
    Xq = np.clip(np.round(Xte / s_x), -128, 127).astype(np.int8)

    cfg = TPUConfig(N=8, UB_AW=13, ACC_AW=12, WB_AW=10, IMEM_AW=9)
    c = compile_mlp(cfg, Xq, layers)
    tdir = os.path.join(ROOT, "sim", "demo")
    gen_tests.finish_compiled(c, Xq, layers, cfg, tdir, "digits_mlp")
    m = model_from_image(c.image); m.run()
    M = Xq.shape[0]
    base = c.act_bases[2]
    logits = unpack_act(m.ub[base:base + ceil_div(10, cfg.N) * M], M, 10, cfg.N)
    pred_q = logits.argmax(1)
    acc_int8 = (pred_q == yte).mean()

    vvp = compile_tb(cfg)
    r = run_test(vvp, os.path.join(tdir, "digits_mlp"))
    rtl_ok = r["status"] == "PASS"
    macs = M * (64 * 32 + 32 * 10)
    res = dict(test_images=int(M), float_acc=float(acc_float), int8_model_acc=float(acc_int8),
               rtl_acc=float(acc_int8) if rtl_ok else None, rtl_status=r["status"],
               rtl_checks=r.get("checks"), rtl_mismatches=r.get("mismatches"),
               cycles=r.get("cycles"), instrs=r.get("instrs"), weight_tiles=r.get("wloads"),
               useful_macs=int(macs), macs_per_cycle=macs / r["cycles"] if r.get("cycles") else None,
               quant=qinfo, program=c.asm,
               confusion=np.histogram2d(yte, pred_q, bins=10, range=[[0, 10], [0, 10]])[0].astype(int).tolist(),
               sample_pred=pred_q[:24].tolist(), sample_true=yte[:24].tolist())
    os.makedirs(os.path.join(ROOT, "sim", "results"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "sim", "results", "digits_demo.json"), "w"), indent=1)
    np.save(os.path.join(ROOT, "sim", "results", "digits_test_images.npy"), Xte[:24])
    print(json.dumps({k: v for k, v in res.items() if k not in ("program", "confusion", "quant")}, indent=1))


if __name__ == "__main__":
    main()
