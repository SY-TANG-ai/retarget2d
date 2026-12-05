#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按 download_plan.json 批量下载 N×M 组合。

设计要点：
  1. gms_hash 与角色无关（已实证），所以每个动作只查一次，缓存复用
  2. 断点续传：目标文件存在且 > 20KB 就跳过，manifest 只记录状态
  3. 401 立刻中止 —— token 失效时继续跑只会把剩余组合都记成失败
  4. 默认串行（--workers 1）；并发只发生在**不同角色**之间，同角色强制串行，
     原因见 main() 里 char_locks 的注释（monitor 的 key 是 character_id）
  5. 每个文件下完立刻校验大小，不攒批（预签名 URL 只有 5 分钟）

用法：
  set MIXAMO_TOKEN=eyJhbGci...
  python mixamo_batch.py --dry-run
  python mixamo_batch.py --limit 3
  python mixamo_batch.py --workers 2
  python mixamo_batch.py
"""

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

BASE = "https://www.mixamo.com/api/v1"
POLL_INTERVAL = 3.0
POLL_TIMEOUT = 200.0


class TokenExpired(RuntimeError):
    """401。并发下不能直接 raise SystemExit（线程里抛出会静默死掉），改用异常+标志。"""


def log(msg):
    print(msg, flush=True)


def safe(s):
    return re.sub(r"[^0-9A-Za-z._-]+", "_", s).strip("_")


class Client(object):
    def __init__(self, token, proxy=None):
        self.token = token
        self.proxy = proxy
        self._tl = threading.local()   # 每线程一个 Session：requests.Session 不是线程安全的

    @property
    def s(self):
        s = getattr(self._tl, "s", None)
        if s is None:
            s = requests.Session()
            s.headers.update({
                "Accept": "application/json",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Api-Key": "mixamo2",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) mixamo-batch/0.1",
            })
            if self.proxy:
                s.proxies.update({"http": self.proxy, "https": self.proxy})
            self._tl.s = s
        return s

    def _req(self, method, path, retries=3, **kw):
        url = path if path.startswith("http") else BASE + path
        headers = {"Authorization": "Bearer " + self.token} if self.token else {}
        kw.setdefault("timeout", 90)
        last = None
        for i in range(retries):
            try:
                r = self.s.request(method, url, headers=headers, **kw)
                if r.status_code in (429, 500, 502, 503, 504):
                    wait = 15 * (i + 1) if r.status_code == 429 else 2 ** i
                    log("      HTTP %d，%ds 后重试" % (r.status_code, wait))
                    time.sleep(wait)
                    last = r
                    continue
                return r
            except requests.RequestException as e:
                log("      网络异常 %r" % e)
                time.sleep(2 ** i)
                last = e
        if isinstance(last, requests.Response):
            return last
        raise RuntimeError("请求失败：%s %s" % (method, path))

    def json_of(self, method, path, **kw):
        r = self._req(method, path, **kw)
        if r.status_code == 401:
            raise TokenExpired("401 token 失效，已中止。重新登录 mixamo.com 取新 token，"
                               "用同一条命令重跑即可续传（存在且 >20KB 视为已完成）")
        if r.status_code != 200 and r.status_code != 202:
            raise RuntimeError("HTTP %d: %s" % (r.status_code, r.text[:200]))
        return r.json()

    def gms(self, motion_id, character_id):
        d = self.json_of("GET", "/products/%s" % motion_id,
                         params={"similar": 0, "character_id": character_id})
        return (d.get("details") or {}).get("gms_hash")

    def export(self, body):
        return self.json_of("POST", "/animations/export", data=json.dumps(body))

    def wait(self, uuid):
        t0 = time.time()
        while True:
            d = self.json_of("GET", "/characters/%s/monitor" % uuid)
            st = d.get("status")
            if st == "completed":
                return d
            if st == "failed":
                raise RuntimeError("导出失败：%r" % (d.get("job_result"),))
            if time.time() - t0 > POLL_TIMEOUT:
                raise RuntimeError("轮询超时")
            time.sleep(POLL_INTERVAL)

    def fetch(self, url, path):
        # 预签名 URL 自带授权，绝不能带 Authorization
        with requests.get(url, stream=True, timeout=180) as r:
            if r.status_code != 200:
                raise RuntimeError("下载 HTTP %d" % r.status_code)
            n = 0
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 16):
                    f.write(chunk)
                    n += len(chunk)
            os.replace(tmp, path)
            return n


def export_body(plan, char_id, motion_name, gh):
    g = dict(gh)
    p = g.get("params")
    if isinstance(p, (list, tuple)):
        vals = []
        for it in p:
            if isinstance(it, dict):
                vals.append(it.get("value", 0))
            elif isinstance(it, (list, tuple)):
                vals.append(it[1] if len(it) > 1 else it[0])
            else:
                vals.append(it)
        g["params"] = ",".join(
            str(int(float(v))) if float(v) == int(float(v)) else ("%g" % float(v)) for v in vals)
    g.setdefault("overdrive", 0)
    t = g.get("trim")
    if isinstance(t, (list, tuple)) and len(t) == 2:
        g["trim"] = [int(round(float(t[0]))), int(round(float(t[1])))]
    return {
        "gms_hash": [g],
        "preferences": dict(plan["preferences"]),
        "character_id": char_id,
        "type": "Motion",
        "product_name": motion_name,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="../data/download_plan_min.json")
    ap.add_argument("--out", default="../data/download_mixamo")
    ap.add_argument("--manifest", default="../data/download_min_manifest.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="本次最多跑 N 个组合（0=全部）")
    ap.add_argument("--delay", type=float, default=1.0, help="每个组合之间的间隔秒数")
    ap.add_argument("--workers", type=int, default=1,
                    help="并发数（默认 1=串行）。>1 时也只在不同角色之间并发")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--proxy", default=os.environ.get("MIXAMO_PROXY", ""))
    args = ap.parse_args()

    plan = json.load(open(args.plan, encoding="utf-8"))
    chars, motions = plan["characters"], plan["motions"]
    total = len(chars) * len(motions)
    os.makedirs(args.out, exist_ok=True)

    # 命名模板：新 plan 带 naming（含 motion_id8），老 plan 只是说明文字就退回旧命名
    template = plan.get("naming") or ""
    if not isinstance(template, str):
        template = ""

    def fname(c, m):
        m8 = m.get("m8") or m["id"][:8]
        if "{char}" in template or "{motion}" in template:
            return template.format(char=safe(c["name"]), motion=safe(m["name"]),
                                   motion_id8=m8)
        if "%s" in template:
            return template % (safe(c["name"]), safe(m["name"]))
        # 认不出来的（例如老 plan 里写的是 "<Char>__<Motion>.fbx"）→ 旧命名
        return "%s__%s.fbx" % (safe(c["name"]), safe(m["name"]))

    todo = []
    for c in chars:
        for m in motions:
            todo.append((c, m, os.path.join(args.out, fname(c, m))))

    # 重名兜底：没有 motion_id8 时同名动作会落到同一个路径，静默互相覆盖
    uniq = len({p for _, _, p in todo})
    if uniq != total:
        raise SystemExit("文件名有重复：这个 plan 的 naming 缺 motion_id8，"
                         "%d 个组合只落成 %d 个文件" % (total, uniq))

    done = sum(1 for _, _, p in todo if os.path.exists(p) and os.path.getsize(p) > 20 * 1024)
    log("计划 %d 个组合（%d 角色 × %d 动作）" % (total, len(chars), len(motions)))
    log("已存在 %d 个，待下 %d 个" % (done, total - done))

    if args.dry_run:
        for i, (c, m, p) in enumerate(todo[:20], 1):
            mark = "skip" if os.path.exists(p) else "    "
            log("  %3d %s %-20s × %-26s -> %s"
                % (i, mark, c["name"][:20], m["name"][:26], os.path.basename(p)))
        if total > 20:
            log("  ... 共 %d 个" % total)
        est = (total - done) * 9 / 60.0 / max(1, args.workers)
        log("预估耗时约 %.0f 分钟（按每个 9 秒、%d 并发估）" % (est, max(1, args.workers)))
        return

    token = os.environ.get("MIXAMO_TOKEN", "").strip()
    if not token:
        raise SystemExit("缺少 MIXAMO_TOKEN 环境变量。\n"
                         "  PowerShell: $env:MIXAMO_TOKEN=\"eyJ...\"\n"
                         "  Bash:       export MIXAMO_TOKEN=eyJ...")

    cli = Client(token, args.proxy or None)
    workers = max(1, args.workers)
    if workers > len(chars):
        raise SystemExit("--workers %d > 角色数 %d：并发只在不同角色之间，多出来的线程必然空等"
                         % (workers, len(chars)))

    # 动作级的 gms_hash 缓存：与角色无关，180 个动作就够
    gh_cache = {}
    gh_lock = threading.Lock()

    # ⚠️ 并发的唯一硬约束：monitor 的 key 是 character_id（不是 job_uuid）。
    # Mixamo 的模型是「角色是持久对象，动画贴上去演一次」——同一角色同时跑两次导出，
    # 第二次会盖掉第一次的当前状态，轮询还会把 A 的 completed 当成 B 的，
    # 结果是「文件名对、内容是另一个动作」，不报错。所以每角色一把锁，强制串行。
    char_locks = {c["id"]: threading.Lock() for c in chars}

    state = {"ok": 0, "fail": 0, "skip": 0, "issued": 0, "fatal": ""}
    st_lock = threading.Lock()

    manifest = open(args.manifest, "a", encoding="utf-8")
    t_start = time.time()

    def run_one(c, m, path):
        """跑一个组合。只返回结果，不打印、不写 manifest —— 那两个动作全放主线程做。"""
        if state["fatal"]:
            return {"status": "capped"}
        if os.path.exists(path) and os.path.getsize(path) > 20 * 1024:
            return {"status": "skip"}
        if args.limit:
            with st_lock:
                if state["issued"] >= args.limit:
                    return {"status": "capped"}
                state["issued"] += 1

        t0 = time.time()
        try:
            with gh_lock:                      # 首次查详情时锁一下，避免同动作重复打接口
                if m["id"] not in gh_cache:
                    gh_cache[m["id"]] = cli.gms(m["id"], c["id"])
                gh = gh_cache[m["id"]]
            if not gh:
                raise RuntimeError("详情里没有 gms_hash")

            with char_locks[c["id"]]:          # 导出 + 轮询必须独占角色
                job = cli.export(export_body(plan, c["id"], m["name"], gh))
                uuid = job.get("uuid") or c["id"]
                done_job = cli.wait(uuid)
            url = done_job.get("job_result")
            if not url:
                raise RuntimeError("completed 但没有 job_result")

            n = cli.fetch(url, path)           # 下载不占角色锁（预签名 URL 5 分钟内有效）
            return {"status": "ok", "bytes": n, "seconds": time.time() - t0}
        except TokenExpired as e:
            with st_lock:
                state["fatal"] = str(e)
            return {"status": "fail", "error": "token 失效", "seconds": time.time() - t0}
        except Exception as e:
            return {"status": "fail", "error": repr(e), "seconds": time.time() - t0}
        finally:
            time.sleep(args.delay)

    def report(c, m, path, r):
        """主线程调用，所以 state / manifest 都不用加锁。"""
        st = r["status"]
        if st == "capped":
            return
        state[st] += 1
        if st == "skip":
            return
        n = state["ok"] + state["fail"] + state["skip"]
        tag = "[%d/%d] %-22s × %-24s" % (n, total, c["name"][:22], m["name"][:24])
        if st == "ok":
            log("%s  OK  %6.1fs  %6.0f KB" % (tag, r["seconds"], r["bytes"] / 1024.0))
            manifest.write(json.dumps({
                "char": c["name"], "char_id": c["id"],
                "motion": m["name"], "motion_id": m["id"], "group": m.get("group"),
                "motion_id8": (m.get("m8") or m["id"][:8]),
                "file": os.path.basename(path), "bytes": r["bytes"],
                "seconds": round(r["seconds"], 1), "status": "ok",
            }, ensure_ascii=False) + "\n")
        else:
            log("%s  FAIL %5.1fs  %s" % (tag, r["seconds"], r["error"]))
            manifest.write(json.dumps({
                "char": c["name"], "motion": m["name"],
                "file": os.path.basename(path), "status": "fail", "error": r["error"],
            }, ensure_ascii=False) + "\n")
        manifest.flush()

    if workers == 1:
        for c, m, path in todo:
            report(c, m, path, run_one(c, m, path))
    else:
        # 提交顺序换成「动作外层」：相邻两个任务必是不同角色，两把锁不会互等。
        # todo 本身仍是「角色外层」（dry-run 读起来是「Abe 都下了什么」）。
        nm = len(motions)
        order = sorted(range(total), key=lambda i: (i % nm, i // nm))
        log("并发 %d：只在不同角色之间并发，同角色强制串行" % workers)
        ex = ThreadPoolExecutor(max_workers=workers)
        try:
            futs = {}
            for i in order:
                c, m, path = todo[i]
                futs[ex.submit(run_one, c, m, path)] = (c, m, path)
            for fu in as_completed(futs):
                c, m, path = futs[fu]
                report(c, m, path, fu.result())
        except KeyboardInterrupt:
            log("\n中断：取消排队任务，等在跑的两个收尾…")
            ex.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)

    manifest.close()
    el = (time.time() - t_start) / 60.0
    log("\n完成：成功 %d，失败 %d，跳过 %d，用时 %.1f 分钟"
        % (state["ok"], state["fail"], state["skip"], el))
    if state["fail"]:
        log("失败清单见 %s（status=fail）" % args.manifest)
    if state["fatal"]:
        raise SystemExit("\n!! %s" % state["fatal"])


if __name__ == "__main__":
    sys.exit(main() or 0)
