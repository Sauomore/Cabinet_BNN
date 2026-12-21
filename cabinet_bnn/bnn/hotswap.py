# -*- coding: utf-8 -*-
"""参数热更新（hot update）运行时：活码表 + 命名快照 + 位级回滚。

为什么能「热」：这个模型里真正 per-token 的参数只有一张
``code_table.param_shadow``（32,000 × k_basis）。k=64 时它是 8.2 MB fp32，
导出的符号码表盘是 32,000 × 64 bit = 250 KB。逐域适配（②）与单 token 编辑
（③）都只动它，不碰主干 —— 于是：

  · activate(name)   把某份快照换进活模型 → 一次 tensor copy；不重启、不重载、
                     不动注意力 / embedding / w2。
  · flip_bits(tok)   把某个 token 的若干「码位」取反 → 它的 W_t 立即变化。
  · reset()          回到 base（启动时那张表）→ 位级精确。
  · snapshot/export  任意时刻把活表存成快照或文件（.pt，只含 param_shadow）。

语义提醒（实测配置）：k=64 的两个 ckpt 是 ``--act-mode identity`` 训练的。
在该模式下 ``ste_sign`` 返回 param_shadow 原值 —— 每个 token 的 64 个数是
连续「软码位」；``flip_bits`` 取反其符号，效果等同于翻转该位的 sign 贡献。
（``--act-mode sign`` 的老模型里 param_shadow 过 sign 成为 ±1 硬码位，同一套
操作仍然成立。）

并发约定：所有写操作都在 ``self.lock`` 内完成。推理侧只要保证「一次前向」
里读到的 param_shadow 是同一份即可 —— 31_serve_chat 用 STATE["lock"] 串行
生成，把同一个锁传给本类，热更新请求就会等在途生成结束，再毫秒级切换。
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Iterable

import torch


class HotUpdateError(ValueError):
    """热更新参数 / 状态不合法。"""


def _to_cpu_fp32(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()


class CodeTableStore:
    """绑定到一个模型的 code_table，管理快照并执行热切换 / 热编辑。"""

    def __init__(self, model, lock: threading.RLock | None = None):
        table = getattr(model, "code_table", None)
        if table is None:
            raise HotUpdateError("模型没有 code_table（不是 code 模式 / k_basis=0？）")
        self.model = model
        self.table = table
        self.lock = lock if lock is not None else threading.RLock()

        self.n_tokens, self.param_bits = (int(x) for x in table.param_shadow.shape)
        self.k_basis = int(table.cfg.k_basis)
        self.effective_bits = min(self.k_basis, self.param_bits)

        self._snapshots: dict[str, torch.Tensor] = {}
        self._meta: dict[str, dict] = {}
        self._order: list[str] = []

        self.active = "base"
        self.dirty = False
        self.version = 0
        self.history: list[dict] = []

        # 启动时把当前表记为 base
        self._store("base", self._capture(), "启动时载入的码表")

    # ------------------------------------------------------------ 内部
    def _capture(self) -> torch.Tensor:
        return _to_cpu_fp32(self.table.param_shadow)

    def _record(self, op: str, **kw) -> None:
        rec = {"v": self.version, "t": round(time.time(), 3), "op": op}
        rec.update(kw)
        self.history.append(rec)
        if len(self.history) > 500:
            self.history = self.history[-500:]

    def _store(self, name: str, tensor: torch.Tensor, note: str = "") -> None:
        if not isinstance(name, str) or not name.strip():
            raise HotUpdateError("快照名不能为空")
        if tuple(tensor.shape) != (self.n_tokens, self.param_bits):
            raise HotUpdateError(
                f"param_shadow 形状不匹配：期望 {(self.n_tokens, self.param_bits)}，"
                f"得到 {tuple(tensor.shape)}")
        if not bool(torch.isfinite(tensor).all()):
            raise HotUpdateError("param_shadow 含 NaN / Inf，拒绝载入")
        self._snapshots[name] = tensor
        if name not in self._order:
            self._order.append(name)
        self._meta[name] = {"note": note, "registered_at": time.time()}

    def _check_name(self, name: str) -> None:
        if name not in self._snapshots:
            raise HotUpdateError(
                f"没有名为 {name!r} 的码表快照（现有：{', '.join(self._order)}）")

    def _check_token(self, token_id: int) -> int:
        try:
            tid = int(token_id)
        except Exception:
            raise HotUpdateError(f"token_id 必须是整数，得到 {token_id!r}") from None
        if not 0 <= tid < self.n_tokens:
            raise HotUpdateError(f"token_id {tid} 超出 [0, {self.n_tokens})")
        return tid

    def _check_bits(self, bits: Iterable[int]) -> list[int]:
        out = []
        for b in bits:
            bi = int(b)
            if not 0 <= bi < self.effective_bits:
                raise HotUpdateError(
                    f"位 {bi} 超出有效范围 [0, {self.effective_bits})"
                    f"（k_basis={self.k_basis}, param_bits={self.param_bits}）")
            if bi in out:
                continue
            out.append(bi)
        if not out:
            raise HotUpdateError("bits 不能为空")
        return out

    # ------------------------------------------------------------ 快照
    def snapshot(self, name: str, note: str = "") -> dict:
        """把当前活码表存为快照（覆盖同名）。"""
        with self.lock:
            self._store(name, self._capture(), note)
            self._record("snapshot", name=name)
            self.dirty = False
        return self.describe(name)

    def register(self, name: str, tensor: torch.Tensor, note: str = "") -> dict:
        """把一份外部 param_shadow（如某域适配后的表）注册为快照。"""
        with self.lock:
            t = torch.as_tensor(tensor)
            self._store(name, _to_cpu_fp32(t), note)
            self._record("register", name=name)
        return self.describe(name)

    def load_checkpoint(self, name: str, path: str | Path, note: str = "") -> dict:
        """从训练 checkpoint（或快照文件）里抽出 param_shadow 注册为 name。

        兼容：训练 ckpt 的 ``code_table.param_shadow``；``param_shadow``；
        快照文件（hotswap 导出的格式）。只取 param_shadow 这一张张量。
        """
        p = Path(path)
        obj = torch.load(str(p), map_location="cpu", weights_only=False)
        sd = obj.get("model", obj) if isinstance(obj, dict) else None
        if not isinstance(sd, dict):
            raise HotUpdateError(f"不认识的文件格式：{p}")
        t = sd.get("param_shadow")
        if t is None:
            t = sd.get("code_table.param_shadow")
        if t is None:
            cands = [k for k in sd if k.endswith("param_shadow")]
            if not cands:
                raise HotUpdateError(f"checkpoint 里找不到 param_shadow：{p}")
            t = sd[cands[0]]
        if not isinstance(t, torch.Tensor):
            raise HotUpdateError(f"{p} 里的 param_shadow 不是张量")
        return self.register(name, t, note or f"from {p.name}")

    def names(self) -> list[str]:
        return list(self._order)

    def describe(self, name: str) -> dict:
        self._check_name(name)
        t = self._snapshots[name]
        return {
            "name": name,
            "note": self._meta[name].get("note", ""),
            "shape": [self.n_tokens, self.param_bits],
            "bytes": t.numel() * 4,
            "active": (name == self.active and not self.dirty),
        }

    # ------------------------------------------------------------ 热切换
    def activate(self, name: str) -> dict:
        """把快照 name 热切换成活码表；返回耗时与版本。"""
        self._check_name(name)
        t0 = time.perf_counter()
        with self.lock, torch.no_grad():
            dst = self.table.param_shadow
            dst.copy_(self._snapshots[name].to(device=dst.device, dtype=dst.dtype))
            if hasattr(self.table, "refresh_codes"):
                self.table.refresh_codes()      # 同步 param_code 诊断缓冲（不参与前向）
            self.version += 1
            self.active = name
            self.dirty = False
            ms = (time.perf_counter() - t0) * 1000.0
            self._record("activate", name=name, ms=round(ms, 3))
        return {"active": name, "version": self.version, "ms": round(ms, 3)}

    def reset(self) -> dict:
        """回到 base。"""
        return self.activate("base")

    # ------------------------------------------------------------ 热编辑
    def flip_bits(self, token_id: int, bits: Iterable[int]) -> dict:
        """把 token 的若干码位取反（param_shadow[t, j] *= −1）。立即生效。"""
        tid = self._check_token(token_id)
        bs = self._check_bits(bits)
        t0 = time.perf_counter()
        with self.lock, torch.no_grad():
            sh = self.table.param_shadow
            for j in bs:
                sh[tid, j] = -sh[tid, j]
            if hasattr(self.table, "refresh_codes"):
                self.table.refresh_codes()
            self.version += 1
            self.dirty = True
            ms = (time.perf_counter() - t0) * 1000.0
            self._record("flip_bits", token=tid, bits=bs, ms=round(ms, 3))
        return {"token_id": tid, "bits": bs, "version": self.version,
                "dirty": True, "ms": round(ms, 3)}

    def set_row(self, token_id: int, values) -> dict:
        """整行替换某个 token 的 param_shadow（长度必须 = param_bits）。"""
        tid = self._check_token(token_id)
        v = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
        if v.numel() != self.param_bits:
            raise HotUpdateError(
                f"values 长度应为 {self.param_bits}，得到 {v.numel()}")
        if not bool(torch.isfinite(v).all()):
            raise HotUpdateError("values 含 NaN / Inf")
        t0 = time.perf_counter()
        with self.lock, torch.no_grad():
            dst = self.table.param_shadow
            dst[tid].copy_(v.to(device=dst.device, dtype=dst.dtype))
            if hasattr(self.table, "refresh_codes"):
                self.table.refresh_codes()
            self.version += 1
            self.dirty = True
            ms = (time.perf_counter() - t0) * 1000.0
            self._record("set_row", token=tid, ms=round(ms, 3))
        return {"token_id": tid, "version": self.version, "dirty": True,
                "ms": round(ms, 3)}

    def row(self, token_id: int) -> list[float]:
        tid = self._check_token(token_id)
        return [float(x) for x in self.table.param_shadow[tid].detach().float().cpu()]

    # ------------------------------------------------------------ 导出 / 导入
    def export(self, name: str, path: str | Path) -> dict:
        """把快照 name 写盘（只含 param_shadow，fp32 CPU）。"""
        self._check_name(name)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        t = self._snapshots[name]
        torch.save({
            "format": "cabinet_bnn.code_table.v1",
            "name": name,
            "note": self._meta[name].get("note", ""),
            "shape": list(t.shape),
            "param_shadow": t,
            "saved_at": time.time(),
        }, str(p))
        return {"name": name, "path": str(p), "bytes": t.numel() * 4,
                "file_bytes": p.stat().st_size}

    def import_(self, name: str, path: str | Path, note: str = "") -> dict:
        """读入 export 写出的快照文件（或任何带 param_shadow 的 ckpt）。"""
        return self.load_checkpoint(name, path, note)

    # ------------------------------------------------------------ 状态
    def status(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "dirty": self.dirty,
            "version": self.version,
            "n_tokens": self.n_tokens,
            "param_bits": self.param_bits,
            "k_basis": self.k_basis,
            "effective_bits": self.effective_bits,
            "live_bytes": self.n_tokens * self.param_bits * 4,
            "tables": [self.describe(n) for n in self._order],
            "history_tail": self.history[-8:],
        }
