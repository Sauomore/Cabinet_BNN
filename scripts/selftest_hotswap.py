# -*- coding: utf-8 -*-
"""
CodeTableStore 参数热更新自检（CPU，秒级）。

验证：
  ① snapshot / activate / reset：切换后 logits 逐位一致；回滚逐位一致
  ② flip_bits：只改目标 token 的目标位；不含该 token 的序列 logits 逐位不变
  ③ set_row / register / export-import / load_checkpoint 往返一致
  ④ 非法输入报 HotUpdateError（未知快照、越界 token、越界位、形状不对）
  ⑤ 多线程混跑 flip / activate / snapshot 无异常，结束后活表回到 base

运行：
    python scripts/selftest_hotswap.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cabinet_bnn.bnn.attention import build_transformer
from cabinet_bnn.bnn import model as bnn_model
from cabinet_bnn.bnn.hotswap import CodeTableStore, HotUpdateError

N_OK = 0


def ok(cond, msg):
    global N_OK
    if not cond:
        raise AssertionError(msg)
    N_OK += 1
    print(f"  PASS  {msg}")


def tiny(seed=0):
    bnn_model.ACT_MODE = "identity"
    bnn_model.CODE_MODE = "identity"
    torch.manual_seed(seed)
    m = build_transformer(vocab_size=128, n_words=128, preset="nano", max_len=32,
                          ffn_mode="code", k_basis=8, rank=4)
    m.eval()
    return m


@torch.no_grad()
def logits(m, x):
    out = m(x)
    return (out[0] if isinstance(out, tuple) else out).float().clone()


def expect_error(fn, msg):
    try:
        fn()
    except HotUpdateError:
        ok(True, msg)
        return
    raise AssertionError("没有抛 HotUpdateError: " + msg)


def main() -> int:
    m = tiny()
    store = CodeTableStore(m)
    ok(store.n_tokens == 128 and store.param_bits == 64 and store.effective_bits == 8,
       f"store: n_tokens={store.n_tokens} param_bits={store.param_bits} k_basis={store.k_basis} → 有效位 {store.effective_bits}")
    ok(store.names() == ["base"] and store.active == "base" and store.version == 0,
       "初始：只有 base 快照，active=base，version=0")
    ok(json.dumps(store.status()) is not None, "status() 可 JSON 序列化")

    x_no7 = torch.tensor([[1, 2, 3, 4, 5, 6, 8, 9, 10, 11]])
    x_with7 = torch.tensor([[1, 2, 7, 4, 5, 6, 8, 9, 10, 11]])
    L0_no = logits(m, x_no7)
    L0_with = logits(m, x_with7)
    pre = m.code_table.param_shadow.detach().clone()

    # ---------- ② flip_bits ----------
    res = store.flip_bits(7, [0, 2])
    after = m.code_table.param_shadow.detach().clone()
    changed = after != pre
    ok(int(changed.sum().item()) == 2, f"flip_bits(7,[0,2]) 只改 2 个数（实际 {int(changed.sum().item())}）")
    ok(changed.any(dim=1).nonzero().flatten().tolist() == [7], "只有 token 7 的行变了，其余 127 行逐位相同")
    ok(bool((after[7, [0, 2]] == -pre[7, [0, 2]]).all()), "被翻的两个数 = 原值的相反数")
    ok(res["version"] == 1 and store.dirty is True, "version=1，dirty=True")
    L1_no = logits(m, x_no7)
    L1_with = logits(m, x_with7)
    ok(torch.equal(L1_no, L0_no), "不含 token 7 的序列：logits 逐位相同（爆炸半径=0）")
    ok(not torch.equal(L1_with, L0_with), "含 token 7 的序列：logits 改变（编辑生效）")

    # ---------- ① 快照 / 切换 / 回滚 ----------
    store.snapshot("edited")
    r = store.activate("base")
    ok(r["active"] == "base" and store.dirty is False, "activate('base') → active=base, dirty=False")
    ok(torch.equal(logits(m, x_with7), L0_with), "回滚到 base：logits 逐位相同")
    ok(torch.equal(m.code_table.param_shadow.detach().cpu(), pre), "回滚到 base：param_shadow 与初始逐位相同")
    store.activate("edited")
    ok(torch.equal(logits(m, x_with7), L1_with), "activate('edited')：恢复编辑后的 logits（逐位）")

    # ---------- ④ 非法输入 ----------
    expect_error(lambda: store.activate("不存在"), "未知快照名 → HotUpdateError")
    expect_error(lambda: store.flip_bits(999, [0]), "token 越界 → HotUpdateError")
    expect_error(lambda: store.flip_bits(0, [8]), "位 8 越界（有效位 0..7）→ HotUpdateError")
    expect_error(lambda: store.flip_bits(0, []), "空 bits → HotUpdateError")
    expect_error(lambda: store.set_row(0, [0.0] * 3), "set_row 长度不对 → HotUpdateError")
    expect_error(lambda: store.register("bad", torch.zeros(3, 4)), "register 形状不对 → HotUpdateError")
    expect_error(lambda: store.register("nan", torch.full((128, 64), float("nan"))), "register 含 NaN → HotUpdateError")

    # ---------- ③ set_row ----------
    store.activate("base")
    row = torch.linspace(-0.05, 0.05, store.param_bits)
    store.set_row(3, row)
    ok(bool(torch.allclose(m.code_table.param_shadow[3].detach().cpu(), row)), "set_row(3) 生效")
    ok([round(x, 6) for x in store.row(3)] == [round(float(x), 6) for x in row], "row(3) 读回一致")
    store.activate("base")
    ok(torch.equal(logits(m, x_with7), L0_with), "set_row 之后 activate('base') 依然逐位回滚")

    # ---------- ③ export / import / load_checkpoint ----------
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        p = td / "edited.pt"
        info = store.export("edited", p)
        ok(p.exists() and info["bytes"] == store.n_tokens * store.param_bits * 4,
           f"export 'edited' → {p.name} ({info['file_bytes']} bytes)")
        m2 = tiny(seed=1)
        s2 = CodeTableStore(m2)
        s2.import_("copy", p)
        ok(torch.equal(s2._snapshots["copy"], store._snapshots["edited"]), "import_ 后快照与导出的 tensor 逐位相同")
        s2.activate("copy")
        ok(torch.equal(m2.code_table.param_shadow.detach().cpu(), store._snapshots["edited"]),
           "在另一个模型上 activate('copy') → 权重逐位一致")
        # 伪造一个训练 checkpoint 格式
        fake = td / "fake_ckpt.pt"
        torch.save({"model": {"code_table.param_shadow": store._snapshots["edited"],
                              "other": torch.zeros(2)}, "step": 1}, fake)
        store.load_checkpoint("from_ckpt", fake)
        ok(torch.equal(store._snapshots["from_ckpt"], store._snapshots["edited"]),
           "load_checkpoint 从 ckpt 的 code_table.param_shadow 注册快照")
        expect_error(lambda: store.load_checkpoint("nope", td / "missing.pt"), "不存在的文件 → 异常（类型不限）") if False else None
        try:
            store.load_checkpoint("nope", td / "missing.pt"); raised = False
        except Exception:
            raised = True
        ok(raised, "不存在的 ckpt 路径 → 抛异常")

    # ---------- ⑤ 线程 ----------
    store.activate("base")
    errs = []

    def worker(k):
        try:
            for i in range(30):
                store.flip_bits((k * 7 + i) % 128, [i % 8])
                store.activate("base")
                store.snapshot("scratch")
        except Exception as e:      # noqa: BLE001
            errs.append(repr(e))

    ths = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    ok(not errs, f"4 线程 × 30 轮 flip/activate/snapshot 无异常（{errs[:1]}）")
    ok(torch.equal(m.code_table.param_shadow.detach().cpu(), store._snapshots["base"]),
       "并发结束后活表逐位等于 base")
    ok(store.version >= 120, f"version 单调递增（现为 {store.version}）")

    print("=" * 66)
    print(f"  全部通过：{N_OK} 项断言")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
