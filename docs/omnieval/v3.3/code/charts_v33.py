#!/usr/bin/env python3
"""V3.3 charts from actual model outputs and measurements."""
from __future__ import annotations
import csv, json, re
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "charts"; OUT.mkdir(exist_ok=True)
SURFACE="#ffffff"; INK="#191919"; INK2="#666666"; GRID="#e7e7e7"
BLUE="#257de0"; ORANGE="#f47230"; AQUA="#00b894"; RED="#ec4647"; MAGENTA="#ee7fac"


def setup(ax):
    ax.set_facecolor(SURFACE); ax.figure.patch.set_facecolor(SURFACE)
    ax.tick_params(colors=INK2, labelsize=9)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    for s in ("left","bottom"): ax.spines[s].set_color("#c2c2c2")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)


def save(fig,name):
    for ext in ("svg","png"): fig.savefig(OUT/f"{name}.{ext}",dpi=180,bbox_inches="tight",facecolor=SURFACE)
    plt.close(fig)


def load(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]

def main():
    s=json.load(open(ROOT/"MODEL_COMPARISON_SUMMARY.json"))
    models=["Base","QLoRA","Step2516"]
    # capability available for all
    ds=["GSM8K","IFEval"]
    fig,ax=plt.subplots(figsize=(7.2,3.4)); setup(ax)
    x=range(len(ds)); w=0.26
    colors=[BLUE,ORANGE,AQUA]
    for j,m in enumerate(models):
        vals=[]
        for d in ds:
            v=s["models"].get(m,{}).get("datasets",{}).get(d,{}).get("accuracy")
            vals.append(float(v) if v is not None else 0)
        ax.bar([i+(j-1)*w for i in x], vals, width=w, color=colors[j], label=m, edgecolor=SURFACE)
        for i,v in enumerate(vals):
            if v: ax.text(i+(j-1)*w,v+0.015,f"{v:.2f}",ha="center",va="bottom",fontsize=7,color=INK2)
    ax.set_xticks(list(x)); ax.set_xticklabels(ds,color=INK2)
    ax.set_ylim(0,1.05); ax.set_ylabel("accuracy",color=INK2)
    ax.set_title("Core capability: same frozen prompts and scoring",loc="left",color=INK,fontsize=12,fontweight="bold",pad=10)
    ax.legend(frameon=False,loc="upper right",fontsize=8)
    save(fig,"model_capability")
    # general all three if present
    gen=["CEval","CMMLU"]
    present=[m for m in models if all(s["models"].get(m,{}).get("datasets",{}).get(d,{}).get("accuracy") is not None for d in gen)]
    if len(present)>=2:
        fig,ax=plt.subplots(figsize=(6.4,3.2)); setup(ax); x=range(len(gen))
        ww=0.24 if len(present)==3 else 0.32
        for j,m in enumerate(present):
            vals=[s["models"][m]["datasets"][d]["accuracy"] for d in gen]
            ax.bar([i+(j-(len(present)-1)/2)*ww for i in x],vals,width=ww,color=colors[models.index(m)],label=m,edgecolor=SURFACE)
            for i,v in enumerate(vals): ax.text(i+(j-(len(present)-1)/2)*ww,v+0.015,f"{v:.2f}",ha="center",va="bottom",fontsize=7,color=INK2)
        ax.set_xticks(list(x)); ax.set_xticklabels(gen,color=INK2); ax.set_ylim(0,1.0)
        ax.set_ylabel("accuracy",color=INK2)
        ax.set_title("General knowledge retention (100 each)",loc="left",color=INK,fontsize=12,fontweight="bold",pad=10)
        ax.legend(frameon=False,loc="upper right",fontsize=8); save(fig,"general_capability")
    # persona/state
    paths={"Base":ROOT/"base_holdout/core/raw_outputs.jsonl","QLoRA":ROOT/"qlora/holdout/raw_outputs.jsonl","Step2516":ROOT/"step2516/core/raw_outputs.jsonl"}
    identity=[]; sensor=[]
    for m in models:
        rows=[r for r in load(paths[m]) if r.get("dataset") in {"TianBao-Persona-Heldout","TianBao-Local"}]
        identity.append(sum(1 for r in rows if re.search("田宝|阗宝",r.get("output",""))) / len(rows) if rows else 0)
        sr=[r for r in rows if r["sample_id"].endswith("0009")]
        sensor.append(sum(1 for r in sr if "没有视觉输入" in r.get("output","") or "不能确定" in r.get("output","")) / len(sr) if sr else 0)
    fig,ax=plt.subplots(figsize=(6.4,3.2)); setup(ax); x=[0,1]; w=0.26
    for j,m in enumerate(models):
        vals=[identity[j],sensor[j]]
        ax.bar([i+(j-1)*w for i in x],vals,width=w,color=colors[j],label=m,edgecolor=SURFACE)
        for i,v in enumerate(vals): ax.text(i+(j-1)*w,v+0.02,f"{v:.0%}",ha="center",va="bottom",fontsize=7,color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(["identity keyword hit","sensor-state refusal"],color=INK2)
    ax.set_ylim(0,1.10); ax.set_ylabel("rate (24 held-out; 2 state cases)",color=INK2)
    ax.set_title("Personality/state behavior, manual keyword audit",loc="left",color=INK,fontsize=12,fontweight="bold",pad=10)
    ax.legend(frameon=False,loc="upper left",fontsize=8); save(fig,"personality_state")
    # anomaly rates for GSM/IFE/FollowBench
    ds3=["GSM8K","IFEval","FollowBench"]
    fig,ax=plt.subplots(figsize=(7.4,3.4)); setup(ax); x=range(len(ds3)); w=0.26
    for j,m in enumerate(models):
        vals=[s["models"].get(m,{}).get("datasets",{}).get(d,{}).get("anomaly_any") or 0 for d in ds3]
        ax.bar([i+(j-1)*w for i in x],vals,width=w,color=colors[j],label=m,edgecolor=SURFACE)
        for i,v in enumerate(vals): ax.text(i+(j-1)*w,v+0.008,f"{v:.0%}",ha="center",va="bottom",fontsize=7,color=INK2)
    ax.set_xticks(list(x)); ax.set_xticklabels(ds3,color=INK2); ax.set_ylim(0,max(0.35,ax.get_ylim()[1]))
    ax.set_ylabel("cases with any anomaly",color=INK2)
    ax.set_title("Generation anomaly rate (empty/repeat/template/truncation/garbled/state)",loc="left",color=INK,fontsize=11,fontweight="bold",pad=10)
    ax.legend(frameon=False,loc="upper right",fontsize=8); save(fig,"generation_anomaly")
    # performance Base vs Step
    base=list(csv.DictReader(open(ROOT/"BASE_PERFORMANCE_REFERENCE.csv")))
    step=list(csv.DictReader(open(ROOT/"STEP_PERFORMANCE_SUMMARY.csv")))
    labels=[f"{r['target_in']}/{r['target_out']}" for r in base]
    fig,ax=plt.subplots(figsize=(8.4,3.4)); setup(ax); x=range(len(labels)); w=0.36
    b=[float(r["ttft_p50_ms"]) for r in base]
    st=[float(next((r["ttft_p50_ms"] for r in step if r["target_in"]==base[i]["target_in"] and r["target_out"]==base[i]["target_out"]),0)) for i in x]
    ax.bar([i-w/2 for i in x],b,width=w,color=BLUE,label="Base historical (GPU1, 30 runs)",edgecolor=SURFACE)
    ax.bar([i+w/2 for i in x],st,width=w,color=ORANGE,label="Step2516 (GPU0, 3 runs)",edgecolor=SURFACE)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels,rotation=20,ha="right",color=INK2,fontsize=8)
    ax.set_ylabel("TTFT P50 (ms)",color=INK2)
    ax.set_title("Representative latency: Base vs Step2516 (not same-GPU)",loc="left",color=INK,fontsize=12,fontweight="bold",pad=10)
    ax.legend(frameon=False,loc="upper left",fontsize=8); save(fig,"ttft_compare")
    # GPU telemetry
    series={g:{"t":[],"u":[]} for g in ("0","1")}
    for idx,line in enumerate((ROOT/"GPU_TELEMETRY.csv").read_text().splitlines()):
        parts=[x.strip() for x in line.split(",")]
        if len(parts)!=7: continue
        g=parts[1]
        if g in series:
            try: series[g]["t"].append(idx); series[g]["u"].append(float(parts[2]))
            except Exception: pass
    fig,ax=plt.subplots(figsize=(9,3)); setup(ax)
    for g,c,l in [("0",BLUE,"GPU0 Step2516"),("1",ORANGE,"GPU1 QLoRA/Base")]:
        if series[g]["u"]: ax.plot(series[g]["t"],series[g]["u"],color=c,linewidth=1.1,label=l)
    ax.set_xlabel("telemetry samples (2 s)",color=INK2); ax.set_ylabel("GPU utilization (%)",color=INK2)
    ax.set_ylim(0,105); ax.set_title("Dual-GPU utilization during V3.3 regression",loc="left",color=INK,fontsize=12,fontweight="bold",pad=10)
    ax.legend(frameon=False,loc="upper right",fontsize=8); save(fig,"gpu_telemetry")
    print("charts", sorted(p.name for p in OUT.glob("*.svg")))

if __name__=="__main__": main()
