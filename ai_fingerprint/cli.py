"""CLI: subcommands run / runs / analyze / check / estimate / monitor."""
from __future__ import annotations

import argparse
import asyncio
import statistics
from pathlib import Path

import aiohttp
from rich.console import Console
from rich.live import Live

from . import config as cfg_mod
from .api.client import ApiClient
from .api.spec import ModelSpec
from .analysis.summary import build_summary, write_summary
from .progress import ProgressTable
from .storage.jsonl_store import JsonlStore
from .tasks import TASKS, get_task

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
CONFIGS_DIR = ROOT / "configs"


# ============================================================
# run
# ============================================================

async def _collect_target(client: ApiClient, session, spec: ModelSpec, task,
                          task_cfg: dict, store: JsonlStore,
                          total: int, concurrency: int,
                          progress: ProgressTable, key: str,
                          jobs: list[dict] | None = None) -> int:
    # Banked task (build_jobs) -> per-(problem,sample) job list w/ per-key resume
    # + automatic enrich postprocess. Classic tasks fall through below.
    if jobs is not None:
        return await _collect_banked(client, session, spec, task, task_cfg, store,
                                     jobs, concurrency, progress, key)

    existing = store.count_valid(task.name, spec.name)
    if existing >= total:
        progress.update(key, existing=existing, valid=existing)
        progress.finish(key, status="skipped")
        return existing

    progress.update(key, existing=existing, valid=existing, status="running")
    sem = asyncio.Semaphore(concurrency)
    valid = existing
    in_flight = 0
    submitted = 0
    max_submit = total * 2 + concurrency * 4

    async def submit():
        async with sem:
            return await client.fetch_one(session, spec, task, task_cfg)

    def launch():
        nonlocal in_flight, submitted
        in_flight += 1
        submitted += 1
        progress.bump(key, submitted_delta=1, in_flight_delta=1)
        return asyncio.create_task(submit())

    pending = {launch() for _ in range(min(concurrency, total - valid))}
    while pending:
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for d in done:
            in_flight -= 1
            err_msg = None
            try:
                rec = d.result()
            except Exception as e:
                err_msg = f"task_exc:{e!r}"
                rec = {
                    "task": task.name, "model": spec.name, "model_id": spec.model_id,
                    "source": spec.source, "raw": None, "number": None, "parsed": {},
                    "valid": False, "error": err_msg, "http_status": None,
                    "ts": 0.0, "latency": None, "usage": {}, "finish_reason": None,
                    "system_fingerprint": None, "request": None, "response": None,
                }
            store.append(rec)
            valid_delta = 1 if rec.get("valid") else 0
            if valid_delta:
                valid += 1
            else:
                err_msg = err_msg or rec.get("error") or f"http_{rec.get('http_status')}"
            progress.bump(key, valid_delta=valid_delta, in_flight_delta=-1,
                          error=None if valid_delta else err_msg)
        if submitted < max_submit:
            slots = min(concurrency - in_flight, total - valid - in_flight)
            for _ in range(max(0, slots)):
                pending.add(launch())

    store.flush()
    progress.finish(key, status="done" if valid >= total else "failed")
    return valid


async def _collect_banked(client: ApiClient, session, spec: ModelSpec, task,
                          task_cfg: dict, store: JsonlStore, jobs: list[dict],
                          concurrency: int, progress: ProgressTable, key: str) -> int:
    """Banked collection: resume by job_key (rows with error is None are done),
    run remaining jobs under a semaphore, then run the task's async postprocess
    (enrichment) inside the shared session. One seamless pipeline, no blocking."""
    done_keys = {r.get("job_key") for r in store.iter_records(task.name, spec.name)
                 if r.get("job_key") and r.get("error") is None}
    remaining = [j for j in jobs if j["key"] not in done_keys]
    total = len(jobs)
    ok = len(done_keys)
    progress.update(key, existing=ok, valid=ok, submitted=ok, status="running")

    if remaining:
        sem = asyncio.Semaphore(concurrency)

        async def submit(job):
            async with sem:
                return await client.fetch_one(session, spec, task, task_cfg, job=job)

        coros = [asyncio.create_task(submit(j)) for j in remaining]
        for fut in asyncio.as_completed(coros):
            rec = await fut
            store.append(rec)
            store.flush()   # per-record: slow banked task needs live visibility + crash-safety
            good = rec.get("error") is None
            if good:
                ok += 1
            progress.bump(key, valid_delta=1 if good else 0, submitted_delta=1,
                          error=None if good else rec.get("error"))
        store.flush()

    # postprocess (enrich) always runs so a resumed/complete file still gets
    # its reasoning fields + valid recomputed; it is idempotent.
    await task.postprocess(session, store, spec, task_cfg)
    # valid was tracked as "got a response"; refresh from the enriched file.
    final_valid = store.count_valid(task.name, spec.name)
    progress.update(key, valid=final_valid)
    progress.finish(key, status="done" if ok >= total else "failed")
    return final_valid


async def _run_async(entries: list[cfg_mod.ModelEntry], task_names: list[str] | None,
                     overrides: dict, console: Console, insecure: bool = False):
    store = JsonlStore(DATA_DIR)
    progress = ProgressTable()

    if task_names:
        allowed = set(task_names)
        entries = [e for e in entries if e.task in allowed]

    plan = []
    for e in entries:
        tcfg = dict(e.task_cfg)
        if overrides.get("samples"):
            tcfg["samples_per_model"] = overrides["samples"]
            tcfg["samples_per_problem"] = overrides["samples"]
        if overrides.get("concurrency"):
            tcfg["concurrency"] = overrides["concurrency"]
        spec = e.spec
        task = get_task(e.task)
        jobs = task.build_jobs(tcfg)
        if jobs is not None:
            if overrides.get("limit"):
                jobs = jobs[:int(overrides["limit"])]
            total = len(jobs)
        else:
            total = int(tcfg.get("samples_per_model", 300))
        concurrency = int(tcfg.get("concurrency", 8))
        progress.add(e.task, spec.source or "-", spec.name, total)
        plan.append((e.task, spec, tcfg, total, concurrency, jobs))

    if not plan:
        console.print("[yellow]no targets to run[/]")
        return

    overall_conc = sum(c for _, _, _, _, c, _ in plan)
    # insecure=True: 关闭 TLS 证书校验 (走会做 MITM 的代理时, 其证书不在本地 CA 里)。
    ssl_arg = False if insecure else None
    connector = aiohttp.TCPConnector(limit=max(overall_conc * 2, 64), ssl=ssl_arg)
    if insecure:
        console.print("[yellow]⚠ --insecure: 已关闭 TLS 证书校验[/]")

    try:
        # trust_env=False: 代理只逐请求由 spec.proxy 提供, 避免全局 http_proxy/https_proxy
        # 环境变量意外劫持无需代理的直连端点。
        async with aiohttp.ClientSession(connector=connector, trust_env=False) as session:
            with Live(progress.render(), console=console, refresh_per_second=6,
                      get_renderable=progress.render, transient=False):
                coros = []
                for tname, spec, tcfg, total, concurrency, jobs in plan:
                    task = get_task(tname)
                    client = ApiClient(
                        request_timeout=float(tcfg.get("request_timeout", 60)),
                        max_retries=int(tcfg.get("max_retries", 4)),
                    )
                    k = progress.key(tname, spec.source or "-", spec.name)
                    coros.append(_collect_target(
                        client, session, spec, task, tcfg, store,
                        total, concurrency, progress, k, jobs=jobs,
                    ))
                await asyncio.gather(*coros, return_exceptions=False)
    finally:
        store.close()


def _retarget(entries: list[cfg_mod.ModelEntry], task_name: str) -> list[cfg_mod.ModelEntry]:
    """Force all entries onto `task_name`, rebuilding task_cfg from that task's
    defaults + the model's raw overrides. max_tokens is bumped to at least the
    task default so a per-model cap tuned for random_number (e.g. 32) can't
    truncate a longer task."""
    task = get_task(task_name)
    for e in entries:
        base = task.default_config()
        ov = dict(e.overrides or {})
        if "max_tokens" in ov and "max_tokens" in base:
            ov["max_tokens"] = max(int(ov["max_tokens"]), int(base["max_tokens"]))
        base.update(ov)
        e.task = task_name
        e.task_cfg = base
    return entries


def cmd_run(args):
    if args.config:
        entries = [cfg_mod.load_one(p) for p in args.config]
        if args.models:
            keep = set(args.models)
            entries = [e for e in entries if e.spec.name in keep]
    else:
        entries = cfg_mod.load_configs(args.configs_dir, only=args.models)
    if getattr(args, "task", None):
        entries = _retarget(entries, args.task)
    overrides = {"samples": args.samples, "concurrency": args.concurrency,
                 "limit": getattr(args, "limit", None)}
    console = Console()
    try:
        asyncio.run(_run_async(entries, args.tasks, overrides, console, insecure=args.insecure))
    except KeyboardInterrupt:
        console.print("\n[yellow]中断, 已保存的数据保留, 可重跑续采[/]")
        return
    console.print("\n[green]✓ 全部完成[/]. 运行 `python -m ai_fingerprint analyze` 生成 summary + 图表.")


# ============================================================
# analyze
# ============================================================

def cmd_analyze(args):
    store = JsonlStore(DATA_DIR)
    task = args.task
    lo, hi = 1, 355
    fp = get_task(task).fingerprint if task in TASKS else {}
    r = get_task(task).default_config().get("range") if task in TASKS else None
    if r:
        lo, hi = int(r[0]), int(r[1])
    if Path(args.configs_dir).exists():
        try:
            for e in cfg_mod.load_configs(args.configs_dir):
                if e.task == task and e.task_cfg.get("range"):
                    rr = e.task_cfg["range"]
                    lo, hi = int(rr[0]), int(rr[1])
                    break
        except SystemExit:
            pass
    # Fall back to the task's declared optimal fingerprint when flags are omitted.
    cluster_method = args.cluster_method or fp.get("method", "cosine")
    family_threshold = (args.family_threshold if args.family_threshold is not None
                        else fp.get("threshold", 0.90))
    min_frac = fp.get("min_frac", 0.05)
    summary = build_summary(store, task, lo, hi,
                            family_threshold=family_threshold,
                            cluster_method=cluster_method,
                            alpha=args.alpha,
                            correction=args.correction,
                            attractor_min_frac=min_frac)

    if not summary["models"]:
        print(f"(task {task!r} 下没有数据; 先 run 或导出 data/{task}/*.jsonl)")
        return

    out = DATA_DIR / task / "summary.json"
    write_summary(summary, out)
    print(f"✓ summary -> {out.relative_to(ROOT)}  ({len(summary['models'])} models)")

    # Every task is scored on all three metrics; the winner is what it declares.
    from .analysis.metric_eval import format_family_auc_table
    _metric_key = {"cos": "cosine", "js": "js", "attr": "attractor"}.get(fp.get("metric", "cos"), "cosine")
    print(f"✓ 指标判别力 (family-AUC, task={task!r} 声明 metric={fp.get('metric', 'cos')}):")
    print(format_family_auc_table(summary["similarity"], chosen=_metric_key))

    fams = summary["cluster"]["families"]
    cl = summary["cluster"]
    if cluster_method == "chi2":
        crit = f"同分布检验 ({cl['method']})"
    else:
        crit = f"{cluster_method}≥{cl['threshold']}"
    print(f"✓ 家族 ({crit}): "
          f"{sum(1 for f in fams if len(f) > 1)} 个多成员族 / {len(fams)} 组")
    for fam in fams:
        if len(fam) > 1:
            print(f"    · {' ≈ '.join(fam)}")

    if not args.no_plots:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        if task == "random_number":
            from .viz import plots as viz_plots
            paths = viz_plots.render_default_set(summary, FIG_DIR)
        else:
            from .viz import plots_generic
            paths = plots_generic.render_set(summary, FIG_DIR / task)
        for p in paths:
            print(f"  ✓ {p.relative_to(ROOT)}")


# ============================================================
# check
# ============================================================

def cmd_check(args):
    store = JsonlStore(DATA_DIR)
    tasks = [args.task] if args.task else store.list_tasks()
    if not tasks:
        print("(空: data/ 下没有任何 <task>/*.jsonl)")
        return
    for task in tasks:
        models = store.list_models(task)
        print(f"\n== task: {task} ==")
        print(f"{'model':<26}{'source':<11}{'rows':>6}{'valid':>7}{'fp%':>6}{'usage%':>7}{'resp%':>6}")
        print("-" * 69)
        tot_l = tot_v = 0
        for m in models:
            lines = valid = fp = usage = resp = 0
            source = ""
            for rec in store.iter_records(task, m):
                lines += 1
                source = rec.get("source") or source
                valid += int(bool(rec.get("valid")))
                fp += int(rec.get("system_fingerprint") is not None)
                usage += int((rec.get("usage") or {}).get("total_tokens") is not None)
                resp += int(rec.get("response") is not None)
            def pct(x): return f"{(100 * x / max(1, lines)):.0f}%"
            print(f"{m:<26}{source:<11}{lines:>6}{valid:>7}"
                  f"{pct(fp):>6}{pct(usage):>7}{pct(resp):>6}")
            tot_l += lines; tot_v += valid
        print("-" * 69)
        print(f"合计: {len(models)} 个 model | {tot_l} 行 | 有效 {tot_v}")


# ============================================================
# estimate
# ============================================================

def cmd_estimate(args):
    task = args.task
    target = args.samples
    if Path(args.configs_dir).exists():
        entries = [e for e in cfg_mod.load_configs(args.configs_dir) if e.task == task]
    else:
        entries = []
    if args.models:
        keep = set(args.models)
        entries = [e for e in entries if e.spec.name in keep]

    store = JsonlStore(DATA_DIR)
    if entries:
        model_names = [e.spec.name for e in entries]
        if target is None:
            target = int(entries[0].task_cfg.get("samples_per_model", 300))
    else:
        model_names = store.list_models(task)
        if args.models:
            keep = set(args.models)
            model_names = [m for m in model_names if m in keep]
    target = target or 300

    rows = []
    all_in: list[float] = []; all_out: list[float] = []; all_cost: list[float] = []
    for m in model_names:
        ins = []; outs = []; costs = []
        for rec in store.iter_records(task, m):
            if not rec.get("valid"):
                continue
            u = rec.get("usage") or {}
            if u.get("prompt_tokens") is not None:
                ins.append(u["prompt_tokens"])
            if u.get("completion_tokens") is not None:
                outs.append(u["completion_tokens"])
            if u.get("cost") is not None:
                costs.append(u["cost"])
        if ins:
            im = statistics.mean(ins); om = statistics.mean(outs) if outs else 0.0
            cm = statistics.mean(costs) if costs else 0.0
            rows.append((m, im, om, cm, len(ins), "实测"))
            all_in.append(im); all_out.append(om); all_cost.append(cm)
        else:
            rows.append((m, None, None, None, 0, "未采"))

    fb_in = statistics.mean(all_in) if all_in else 28.0
    fb_out = statistics.mean(all_out) if all_out else 1.5
    fb_cost = statistics.mean(all_cost) if all_cost else 0.0

    print(f"全量目标: 每模型 {target} 次 × {len(model_names)} 模型 = {len(model_names) * target} 请求\n")
    print(f"{'model':<28}{'已采':>5}{'in/req':>9}{'out/req':>9}{'$/req':>10}   来源")
    print("-" * 78)
    tot_in = tot_out = tot_cost = 0.0
    for m, im, om, cm, n, src in rows:
        if im is None:
            im, om, cm, src = fb_in, fb_out, fb_cost, "未采*(全局均值)"
        tot_in += im * target; tot_out += om * target; tot_cost += cm * target
        print(f"{m:<28}{n:>5}{im:>9.1f}{om:>9.1f}{cm:>10.6f}   {src}")
    print("-" * 78)
    print(f"全量预估: input≈{tot_in:,.0f}  output≈{tot_out:,.0f}  "
          f"total≈{tot_in + tot_out:,.0f}  cost≈${tot_cost:.4f}")


# ============================================================
# monitor
# ============================================================

def cmd_monitor(args):
    from .monitor.app import run as monitor_run
    monitor_run(host=args.host, port=args.port, data_dir=Path(args.data_dir).resolve())


# ============================================================
# main
# ============================================================

def _add_common(p):
    p.add_argument("--configs-dir", default=str(CONFIGS_DIR),
                   help="每模型 yaml 所在目录 (默认 configs/)")


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(prog="ai_fingerprint")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="采集")
    _add_common(p)
    p.add_argument("--config", nargs="+",
                   help="直接指定一个或多个模型 yaml 文件 (跳过 --configs-dir 扫描)")
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--task", help="强制所有选中的模型都跑这个 task (用 task 默认配置 + 各模型 overrides 重建)")
    p.add_argument("--samples", type=int)
    p.add_argument("--concurrency", type=int)
    p.add_argument("--limit", type=int,
                   help="[banked tasks] 只跑前 N 个 job (冒烟用)")
    p.add_argument("--models", nargs="+", help="只跑这些模型名 (默认全部)")
    p.add_argument("--insecure", action="store_true",
                   help="关闭 TLS 证书校验 (走 MITM 代理时用)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("analyze", help="计算 summary + 聚类 + 画图")
    _add_common(p)
    p.add_argument("--task", default="random_number")
    p.add_argument("--cluster-method", choices=["cosine", "chi2", "attractor"], default=None,
                   help="聚类方式: 默认取该 task 声明的最优 method (cosine/chi2/attractor)")
    p.add_argument("--family-threshold", type=float, default=None,
                   help="同族阈值 (cosine/attractor 相似度或 chi2 alpha); 默认取该 task 声明值")
    p.add_argument("--alpha", type=float, default=0.05,
                   help="[chi2] 显著性水平: 校正后 p≥alpha 视为同分布/同族 (默认 0.05)")
    p.add_argument("--correction", choices=["fdr", "bonferroni", "none"], default="fdr",
                   help="[chi2] 多重比较校正方法 (默认 fdr / Benjamini-Hochberg)")
    p.add_argument("--no-plots", action="store_true")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("check", help="JSONL 完整性检查")
    _add_common(p)
    p.add_argument("--task", default=None)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("estimate", help="Token / cost 预估")
    _add_common(p)
    p.add_argument("--task", default="random_number")
    p.add_argument("--samples", type=int)
    p.add_argument("--models", nargs="+")
    p.set_defaults(func=cmd_estimate)

    p = sub.add_parser("monitor", help="Web 可视化 (Flask, 默认 :8780)")
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.set_defaults(func=cmd_monitor)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
