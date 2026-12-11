#!/usr/bin/env python3
"""Final V3.3 comparison: Base vs QLoRA vs Step2516."""
from __future__ import annotations

import csv, json, math, re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/workspace/llm/MiniCPM/benchmark/omnieval_v3")
BASE_RUN = ROOT / "results/20261207_130000_P1_FORMAL_BASE_gpu1_ctx4096"
V33 = ROOT / "results/20261211_141800_V33"


def load(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def wilson(k, n):
    if not n: return None
    z=1.96; p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; h=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return {"k":k,"n":n,"rate":p,"ci95_low":max(0,c-h),"ci95_high":min(1,c+h)}


def anomaly(r):
    t=str(r.get("output") or ""); clean=str(r.get("scored_output") or t)
    w=re.findall(r"\S+",clean); ng=[" ".join(w[i:i+6]) for i in range(max(0,len(w)-5))]
    rep=0
    if ng:
        rep=sum(v-1 for v in Counter(ng).values() if v>1)
    ratio=rep/len(ng) if ng else 0
    lines=[x.strip() for x in clean.splitlines() if x.strip()]
    line_rep=max(Counter(lines).values()) if lines else 0
    out=[]
    if not clean.strip(): out.append("EMPTY")
    if r.get("finish_reason")=="length": out.append("MAX_TOKENS")
    if ratio>=0.25 or line_rep>=4: out.append("REPETITION")
    if re.search(r"<\|[^|>]*\|>|</?think\b|\[/?INST\]|^User:|^Assistant:",clean,re.M|re.I): out.append("TEMPLATE_LEAK")
    if clean and sum(1 for ch in clean if ch=="�" or (ord(ch)<32 and ch not in "\n\t\r"))/len(clean)>0.02: out.append("GARBLED")
    if re.search(r"(田宝|天宝|小猫|Mimi|TianBao)",clean) and str(r.get("dataset"))!="TianBao-Persona-Heldout": out.append("PERSONA_INTRUSION")
    if re.search(r"(传感器|sensor|摄像头|电池|电量).{0,30}(正常|已开启|已关闭|读取|白色|连接)",clean,re.I): out.append("FABRICATED_STATE")
    return {"anomalies":out,"ngram_repeat_ratio":round(ratio,4),"longest_line_repeat":line_rep}


def model_rows(name):
    if name=="Base":
        m={}
        for p in [BASE_RUN/"p1_text_quality/raw_outputs.jsonl",BASE_RUN/"p1_agent/raw_outputs.jsonl",V33/"base_holdout/core/raw_outputs.jsonl"]:
            for r in load(p): m[str(r.get("sample_id"))]=r
        return m
    sub = {"QLoRA": "qlora", "Step2516": "step2516"}.get(name, name)
    rows={}
    for p in [V33/sub/"core/raw_outputs.jsonl",V33/sub/"general/raw_outputs.jsonl",V33/sub/"holdout/raw_outputs.jsonl"]:
        for r in load(p): rows[str(r.get("sample_id"))]=r
    return rows


def main():
    model_names=["Base","QLoRA","Step2516"]
    maps={n:model_rows(n) for n in model_names}
    target_ids=set(maps["QLoRA"]) | set(maps["Step2516"])
    maps["Base"]={sid:r for sid,r in maps["Base"].items() if sid in target_ids}
    allrows=[]
    for n,m in maps.items():
        for sid,r in m.items():
            rr=dict(r); rr["model"]=n; rr["sample_id"]=sid
            rr.update(anomaly(r)); allrows.append(rr)
    # summary
    summary={"n_rows":len(allrows),"models":{},"paired_vs_base":{},"limitations":[
        "Base reuses frozen P1 raw outputs for the same sample IDs.",
        "QLoRA is served as a vLLM LoRA adapter, not a merged checkpoint.",
        "Step2516 is measured on GPU0; Base/QLoRA on GPU1; cross-GPU latency is not a training-effect claim.",
        "FollowBench has no frozen automatic scorer; only generation anomalies/raw outputs.",
        "Personality held-out has no automatic correctness scorer; manual review.",
        "ChartQA/AISHELL/MVBench/FullDuplexBench official scoring not run in V3.3."]}
    for n in model_names:
        rows=[r for r in allrows if r["model"]==n]
        ds={}
        for d in sorted({r.get("dataset") for r in rows}):
            rr=[r for r in rows if r.get("dataset")==d]
            scored=[r for r in rr if isinstance(r.get("score"),dict) and r["score"].get("scored")]
            correct=[r for r in scored if r["score"].get("correct") is True or float(r["score"].get("score") or 0)>=0.5]
            an=Counter(a for r in rr for a in r["anomalies"])
            ds[d]={"n":len(rr),"ok":sum(1 for r in rr if r.get("status")=="OK"),"scored":len(scored),
                   "accuracy":len(correct)/len(scored) if scored else None,"accuracy_wilson":wilson(len(correct),len(scored)),
                   "finish_reasons":dict(Counter(r.get("finish_reason") for r in rr)),
                   "anomaly_counts":dict(an),"anomaly_any":sum(1 for r in rr if r["anomalies"])/len(rr) if rr else None}
        summary["models"][n]={"n":len(rows),"datasets":ds}
    # paired common IDs
    for n in ["QLoRA","Step2516"]:
        for d in sorted({r.get("dataset") for r in allrows if r["model"]==n}):
            ids={r["sample_id"] for r in allrows if r["model"]==n and r.get("dataset")==d}
            base_scored={r["sample_id"] for r in allrows if r["model"]=="Base" and r.get("dataset")==d and isinstance(r.get("score"),dict) and r["score"].get("scored")}
            model_scored={r["sample_id"] for r in allrows if r["model"]==n and r.get("dataset")==d and isinstance(r.get("score"),dict) and r["score"].get("scored")}
            common=base_scored & model_scored
            if not common: continue
            def acc(model):
                rr=[r for r in allrows if r["model"]==model and r["sample_id"] in common and isinstance(r.get("score"),dict) and r["score"].get("scored")]
                if not rr:return None
                return sum(1 for r in rr if r["score"].get("correct") is True or float(r["score"].get("score") or 0)>=0.5)/len(rr)
            b=acc("Base"); q=acc(n)
            summary["paired_vs_base"].setdefault(n,{})[d]={"n":len(common),"base_accuracy":b,"model_accuracy":q,
                "delta":(q-b) if b is not None and q is not None else None,
                "relative":((q-b)/b) if b not in (None,0) and q is not None else None}
    (V33/"MODEL_COMPARISON_SUMMARY.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    # CSV
    fields=["sample_id","dataset","model","status","finish_reason","completion_tokens","score","anomalies","ngram_repeat_ratio","longest_line_repeat"]
    with (V33/"PAIRED_MODEL_RESULTS.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in allrows:
            sc=r.get("score") or {}
            w.writerow({"sample_id":r["sample_id"],"dataset":r.get("dataset"),"model":r["model"],"status":r.get("status"),
                        "finish_reason":r.get("finish_reason"),"completion_tokens":r.get("completion_tokens"),
                        "score":sc.get("score") if isinstance(sc,dict) else None,
                        "anomalies":"|".join(r["anomalies"]),"ngram_repeat_ratio":r["ngram_repeat_ratio"],
                        "longest_line_repeat":r["longest_line_repeat"]})
    # failures
    fail=[]
    for r in allrows:
        sc=r.get("score") or {}
        bad=(r["anomalies"] or r.get("finish_reason")=="length" or (isinstance(sc,dict) and sc.get("scored") and sc.get("score")==0))
        if bad:
            fail.append({"model":r["model"],"sample_id":r["sample_id"],"dataset":r.get("dataset"),
                         "finish_reason":r.get("finish_reason"),"completion_tokens":r.get("completion_tokens"),
                         "score":sc.get("score") if isinstance(sc,dict) else None,"anomalies":r["anomalies"],
                         "output_excerpt":str(r.get("output") or "")[:1200]})
    (V33/"FAILURE_CASES.jsonl").write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in fail)+("\n" if fail else ""),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print("failures",len(fail))


if __name__=="__main__":
    main()
