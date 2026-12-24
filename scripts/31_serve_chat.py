# -*- coding: utf-8 -*-
"""
Cabinet-BNN 对话服务：把训练好的模型接到浏览器。

设计取舍：
    · 零额外依赖 —— 只用标准库 http.server。装了 flask/gradio 也行，
      但别人 clone 下来最怕「还差一个包」，所以坚持用标准库。
    · SSE 流式输出 —— 逐 token 推送，不用等整段生成完。
    · 单模型常驻显存 —— 启动时加载一次，之后每次请求复用。
    · 带 KV cache 的增量生成 —— 见 BNNTransformerLM.generate。

⚠️ 关于「对话」的重要说明：
    这是【基座模型】，不是指令微调模型。它学到的是「续写」而不是「回答」。
    所以界面按【续写】设计：你给一段开头，它往下接。
    写「问：…\\n答：」这种格式会更像问答，因为语料里有这种结构。

用法：
    python scripts/31_serve_chat.py --ckpt results/lm_base_mixed/final.pt
    python scripts/31_serve_chat.py --data-dir data/corpus_mixed --port 8000
然后浏览器打开 http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from cabinet_bnn.bnn.attention import build_transformer
from cabinet_bnn.bnn.hotswap import CodeTableStore, HotUpdateError

# 全局模型状态（单例）
# lock 用 RLock：_hot() 持有它后再调 CodeTableStore（同一个锁）不会自锁
STATE: dict = {"model": None, "tok": None, "lock": threading.RLock(),
               "info": {}, "device": None, "store": None}
HTML_PATH = ROOT / "web" / "chat.html"


# ---------------------------------------------------------------- 模型

def load_model(ckpt: Path, data_dir: Path, device: torch.device):
    """加载模型与 tokenizer。返回 (model, tokenizer, info)。"""
    from tokenizers import Tokenizer
    stats = json.loads((data_dir / "data_stats.json").read_text(encoding="utf-8"))
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    a = ck.get("args", {})
    # 还原激活模式（默认 'sign'；k=64 ckpt 是 'identity' 训练的）
    from cabinet_bnn.bnn import model as _bnn_model
    _bnn_model.ACT_MODE = a.get("act_mode", "sign")
    _bnn_model.CODE_MODE = a.get("code_mode", a.get("act_mode", "sign"))
    from cabinet_bnn.bnn import attention as _bnn_attn
    _bnn_attn.REL_BIAS_KIND = a.get("attn_rel_bias", "none")
    _bnn_attn.REL_BIAS_INIT = float(a.get("rel_bias_init", 0.1))
    _bnn_attn.ATTN_CODE_ON = bool(a.get("attn_code", False))
    _bnn_attn.ATTN_CODE_RANK = int(a.get("attn_code_rank", 32))
    _bnn_attn.ATTN_NATIVE = a.get("attn_native", "none")
    _bnn_attn.ATTN_NATIVE_TOPK = int(a.get("attn_native_topk", 16))
    _bnn_attn.ATTN_NATIVE_TEMP = float(a.get("attn_native_temp", 4.0))
    _bnn_attn.ATTN_CARA_KEYS = a.get("attn_cara_keys", "mix")
    _bnn_attn.ATTN_CARA_ALIBI = a.get("attn_cara_alibi", "off")
    _bnn_attn.ATTN_CARA_ALIBI_M0 = float(a.get("attn_cara_alibi_m0", 0.30))
    _bnn_attn.ATTN_CARA_ALIBI_RATIO = float(a.get("attn_cara_alibi_ratio", 0.65))
    _bnn_attn.ATTN_CARA_GATE = float(a.get("attn_cara_gate", 0.0))
    _bnn_attn.ATTN_CARA_KEY_CTX = bool(a.get("attn_cara_key_ctx", False))
    _bnn_attn.ATTN_CARA_KEY_RANK = int(a.get("attn_cara_key_rank", 8))
    _bnn_attn.ATTN_CARA_KEY_GAMMA = float(a.get("attn_cara_key_gamma", 0.05))
    _bnn_attn.ATTN_CARA_RELPOS = bool(a.get("attn_cara_relpos", False))
    _bnn_attn.ATTN_CARA_RELPOS_MAX = int(a.get("attn_cara_relpos_max", 256))
    _bnn_attn.ATTN_CARA_RELPOS_INIT = a.get("attn_cara_relpos_init", "alibi")
    _bnn_attn.ATTN_CARA_VO_RANK = int(a.get("attn_cara_vo_rank", 0))
    model = build_transformer(
        vocab_size=stats["vocab_size"], n_words=stats["vocab_size"],
        preset=a.get("preset", "base"), max_len=a.get("ctx", 256),
        ffn_mode=a.get("ffn_mode", "global"),
        k_basis=a.get("k_basis", 8), rank=a.get("rank", 32),  # 与 ckpt 一致
        head_mode=a.get("head_mode", "linear"),
    ).to(device)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    model.eval()
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    info = {
        "ckpt": str(ckpt),
        "params": sum(p.numel() for p in model.parameters()),
        "step": ck.get("step"),
        "val_loss": ck.get("val_loss"),
        "vocab": stats["vocab_size"],
        "ctx": model.cfg.max_len,
        "preset": a.get("preset", "base"),
        "data_dir": str(data_dir),
        "missing_keys": len(missing),
        "device": str(device),
    }
    return model, tok, info


# ---------------------------------------------------------------- 生成

@torch.no_grad()
def stream_generate(prompt: str, max_new: int, temperature: float,
                    top_k: int, repetition_penalty: float, seed: int | None):
    """逐 token 生成，yield (token_id, text, finished)。"""
    model, tok = STATE["model"], STATE["tok"]
    device = STATE["device"]
    if seed is not None:
        torch.manual_seed(seed)

    ids = tok.encode(prompt).ids if prompt else [tok.token_to_id("<bos>")]
    ctx = model.cfg.max_len
    # 上下文超长时保留尾部
    if len(ids) >= ctx:
        ids = ids[-(ctx - 1):]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    caches = None
    out_ids = list(ids)
    produced: list[int] = []

    for _ in range(max_new):
        cur = idx if caches is None else idx[:, -1:]
        logits, caches = model(cur, None, caches, return_caches=True,
                               token_ids=idx)
        logits = logits[:, -1, :].float()

        # 重复惩罚：降低已出现 token 的分数
        if repetition_penalty and repetition_penalty != 1.0 and produced:
            uniq = torch.tensor(sorted(set(produced)), device=device)
            logits[0, uniq] /= repetition_penalty

        logits = logits / max(temperature, 1e-6)
        if top_k and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
            logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
        probs = F.softmax(logits, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1).item())

        produced.append(nxt)
        out_ids.append(nxt)
        idx = torch.cat([idx, torch.tensor([[nxt]], device=device)], dim=1)
        if len(out_ids) > ctx:
            out_ids = out_ids[-ctx:]

        text = tok.decode(produced)
        yield nxt, text, False

    yield None, tok.decode(produced), True


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "CabinetBNN/1.0"

    def log_message(self, fmt, *args):        # 静音默认日志
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _read_json(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    # ---------------- 参数热更新 API ----------------
    #  GET  /api/code_tables                      → 状态（快照列表 / active / version）
    #  POST /api/code_tables/activate  {name}     → 热切换某份码表（等当前生成结束）
    #  POST /api/code_tables/reset                → 回到 base
    #  POST /api/code_tables/flip      {token,bits}→ 单 token 码位取反
    #  POST /api/code_tables/snapshot  {name,note}→ 当前活表存为快照
    #  POST /api/code_tables/load      {name,path}→ 从 ckpt / 导出文件热注册一张码表
    def _hot(self, path: str):
        store = STATE.get("store")
        if store is None:
            self._send_json(409, {"ok": False,
                                  "error": "当前模型没有 code_table（不是 code 模式）"})
            return
        try:
            if path == "/api/code_tables" and self.command == "GET":
                st = store.status()
                st["ok"] = True
                self._send_json(200, st)
                return
            if self.command != "POST":
                self._send_json(405, {"ok": False, "error": "method not allowed"})
                return
            req = self._read_json()
            with STATE["lock"]:            # 与 /generate 串行：等在途生成结束，再毫秒级生效
                if path == "/api/code_tables/activate":
                    r = store.activate(str(req.get("name", "")))
                elif path == "/api/code_tables/reset":
                    r = store.reset()
                elif path == "/api/code_tables/snapshot":
                    r = store.snapshot(str(req.get("name", "")), str(req.get("note", "")))
                elif path == "/api/code_tables/flip":
                    tok = req.get("token")
                    if isinstance(tok, str) and tok and not tok.lstrip("-").isdigit():
                        tid = int(STATE["tok"].encode(tok).ids[0])
                    else:
                        tid = int(tok)
                    r = store.flip_bits(tid, req.get("bits", []))
                elif path == "/api/code_tables/load":
                    r = store.load_checkpoint(str(req.get("name", "")),
                                              str(req.get("path", "")),
                                              str(req.get("note", "")))
                else:
                    self._send_json(404, {"ok": False, "error": "unknown hot endpoint"})
                    return
                st = store.status()
                st["ok"] = True
                st["result"] = r
            self._send_json(200, st)
        except (HotUpdateError, ValueError, KeyError, OSError, TypeError) as e:
            self._send_json(400, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        except Exception as e:  # noqa: BLE001
            self._send_json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            if not HTML_PATH.exists():
                self._send(500, b"web/chat.html not found",
                           "text/plain; charset=utf-8")
                return
            self._send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
        elif u.path == "/info":
            self._send(200, json.dumps(STATE["info"], ensure_ascii=False,
                                       indent=2).encode("utf-8"),
                       "application/json; charset=utf-8")
        elif u.path == "/api/code_tables":
            self._hot(u.path)
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self):
        u = urlparse(self.path)
        if u.path.startswith("/api/code_tables"):
            self._hot(u.path)
            return
        if u.path != "/generate":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception as e:
            self._send(400, str(e).encode("utf-8"), "text/plain; charset=utf-8")
            return

        prompt = req.get("prompt", "")
        max_new = int(req.get("max_new", 80))
        temp = float(req.get("temperature", 0.8))
        top_k = int(req.get("top_k", 40))
        rep = float(req.get("repetition_penalty", 1.0))
        seed = req.get("seed")

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

        t0 = time.time()
        ntok = 0
        try:
            with STATE["lock"]:                     # 串行化，避免并发抢显存
                for _tid, text, done in stream_generate(
                        prompt, max_new, temp, top_k, rep, seed):
                    ntok += 1
                    payload = json.dumps({"text": text, "done": done},
                                         ensure_ascii=False)
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    if done:
                        break
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            dt = time.time() - t0
            meta = json.dumps({"info": True, "tokens": ntok,
                               "seconds": round(dt, 2),
                               "tok_per_s": round(ntok / max(dt, 1e-6), 1)},
                              ensure_ascii=False)
            try:
                self.wfile.write(f"data: {meta}\n\n".encode("utf-8"))
                self.wfile.flush()
            except Exception:
                pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Cabinet-BNN 对话服务")
    ap.add_argument("--ckpt", type=Path,
                    default=ROOT / "results/lm_base_1ep/final.pt",
                    help="默认用 lm_base_1ep —— 这是【事实探针 7/12】的可用基座。"
                         "注意 lm_base_mixed 是失败产物（2/12），别误用。")
    ap.add_argument("--data-dir", type=Path,
                    default=ROOT / "data/corpus_all")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--hot-table", action="append", default=[], metavar="NAME=PATH",
                    help="启动时预载一张可热切换的码表快照（ckpt 或 hotswap 导出文件），可重复")
    args = ap.parse_args()

    if not args.ckpt.exists():
        print(f"找不到模型 {args.ckpt}")
        return 1
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print("Cabinet-BNN 对话服务")
    print("=" * 72)
    print(f"  加载 {args.ckpt} …")
    t0 = time.time()
    model, tok, info = load_model(args.ckpt, args.data_dir, device)
    STATE.update({"model": model, "tok": tok, "device": device, "info": info})
    if getattr(model, "code_table", None) is not None:
        STATE["store"] = CodeTableStore(model, lock=STATE["lock"])
        for spec in args.hot_table:
            if "=" not in spec:
                raise SystemExit(f"--hot-table 需要 NAME=PATH，收到 {spec!r}")
            nm, pp = spec.split("=", 1)
            STATE["store"].load_checkpoint(nm, pp, note="cli --hot-table")
            print(f"  [热更新] 预载码表快照 {nm!r} ← {pp}")
    info["hot_update"] = STATE["store"] is not None

    print(f"  参数量 {info['params']:,}   step {info['step']}   "
          f"val_loss {info['val_loss']:.4f}   词表 {info['vocab']:,}   "
          f"ctx {info['ctx']}")
    print(f"  设备 {device}   加载用时 {time.time()-t0:.1f}s")
    if STATE["store"] is not None:
        _st = STATE["store"]
        print(f"  [热更新] 码表 {_st.n_tokens}×{_st.param_bits}（{_st.n_tokens*_st.param_bits*4:,} bytes）"
              f"  有效位 {_st.effective_bits}  快照 {_st.names()}")
        print("           GET  /api/code_tables ｜ POST /activate {name} ｜ /reset ｜ /flip {token,bits}")
        print("           POST /snapshot {name,note} ｜ /load {name,path}")
    print()
    print(f"  打开 http://{args.host}:{args.port}")
    print("  ⚠️ 这是【基座模型】，擅长续写而不是问答。")
    print("     想要更像问答，可以写「问：…\n答：」这样的格式。")
    print("  Ctrl+C 停止")
    print("=" * 72)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(
            f"http://{args.host}:{args.port}")).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
