"""Audit historical inversion episodes without making network requests."""
import argparse
import json
from pathlib import Path

import polars as pl

from src.core.gpu_metrics import GPUMetrics
from src.eval.metrics_tracker import _answer_scores


def audit(run: Path) -> Path:
    metadata = json.loads((run / "run.json").read_text())
    episodes = pl.read_parquet(run / "telemetry_episodes.parquet")
    ids = episodes.filter(
        pl.col("policy_name").is_in(["ours", "ours_splay_dri"]) & (pl.col("inversion_count") > 0)
    )["task_id"].to_list()
    traces = {}
    for line in (run / "traces.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        if "constraint_judgments" in row:
            traces[row["run"]["sample_id"], row["trace"]["policy"]] = row["trace"]
    metrics = GPUMetrics(**metadata["metrics"])
    lines = ["# 反转回合微观归因", "",
             "URL 采用日志中的精确请求地址，分别比较实际尝试和成功获得正文的集合。双空集合记为不可比较。",
             "观测长度和实体数按旧指标模型重建。引用的动作文字来自轨迹。", ""]
    for task_id in sorted(ids):
        ours = traces[task_id, "ours_splay_dri"]
        static = traces.get((task_id, "static_hier"))
        lines += [f"## {task_id}", "", ours["query"], "", f"- 标准答案　{ours['ground_truth']}"]
        for label, trace in (("Ours", ours), ("Static-Hier", static)):
            if trace is None:
                lines.append(f"- {label}　未完成评判")
                continue
            canonical = trace.get("final_canonical_answer") or trace["final_answer"]
            exact, f1, _ = _answer_scores(canonical, trace["ground_truth"])
            lines.append(f"- {label}　{canonical}（EM {exact:g}，F1 {f1:.3f}，{len(trace['steps'])} 步）")
        if static:
            for success in (False, True):
                left, right = [
                    {s["payload"].strip() for s in trace["steps"]
                     if s["applied"] and s["action_type"] == "TOOL_CALL" and s["target"] == "read_webpage"
                     and (not success or s["observation"] is not None)}
                    for trace in (ours, static)
                ]
                union = left | right
                score = f"{len(left & right) / len(union):.3f}" if union else "不可比较"
                label = "成功抓取" if success else "尝试访问"
                lines.append(f"- {label} Jaccard {score}（交集 {len(left & right)}，并集 {len(union)}）")
                for title, urls in (("Ours", left), ("Static-Hier", right)):
                    lines.append(f"  - {title}　" + ("，".join(f"`{u}`" for u in sorted(urls)) or "空集"))
        for event in ours["transitions"]:
            step = event["step"]
            child, parent = event["new_dri_id"], event["old_dri_id"]
            observations = ["\n".join(s["observation"] for s in ours["steps"]
                            if s["step"] < step and s["node_id"] == node and s["observation"] is not None)
                            for node in (child, parent)]
            entities = metrics._context_entities(*observations)
            child_tokens, parent_tokens = [metrics._tokens(text) for text in observations]
            import numpy as np
            unique = np.setdiff1d(child_tokens[1], parent_tokens[1]).size
            lines += [f"- 第 {step} 步反转，原因 `{event['reason']}`",
                      f"  - 子节点 {child}　总 token {child_tokens[0]}，相对父节点独有 token {unique}，实体 {len(entities[0])}",
                      f"  - 父节点 {parent}　总 token {parent_tokens[0]}，实体 {len(entities[1])}"]
            following = [s for s in ours["steps"] if s["step"] > step]
            lines.extend(f"  - 第 {s['step']} 步 {s['node_id']} `{s['action_type']}`"
                         + (f"（{s['error']}）" if s.get("error") else "")
                         for s in following)
            if not any(s["action_type"] == "CONSULT_ORACLE" and s["applied"] for s in following):
                threshold = metadata["inversion_criteria"]["oracle_watchdog_steps"]
                lines.append(f"  - 未主动咨询，且提级后在达到 {threshold} 步看门狗门槛前交卷。")
        lines += [""]
    output = run / "inversion_6_cases_audit.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Audited {len(ids)} cases: {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    audit(parser.parse_args().run_directory)
