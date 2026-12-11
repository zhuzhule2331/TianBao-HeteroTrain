#!/usr/bin/env python3
"""V3.4 multimodal/prompt charts; normalizes SVG whitespace."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).parent))
from normalize_svg import normalize

RUN=Path(__file__).resolve().parent
OUT=RUN/"charts"; OUT.mkdir(exist_ok=True)
SURFACE="#ffffff"; INK="#191919"; INK2="#666666"; GRID="#e7e7e7"; BLUE="#257de0"; ORANGE="#f47230"; AQUA="#00b894"; RED="#ec4647"

def setup(ax):
 ax.set_facecolor(SURFACE); ax.figure.patch.set_facecolor(SURFACE)
 ax.tick_params(colors=INK2,labelsize=9)
 for s in ("top","right"): ax.spines[s].set_visible(False)
 for s in ("left","bottom"): ax.spines[s].set_color("#c2c2c2")
 ax.grid(axis="y",color=GRID,linewidth=.8,zorder=0)

def save(fig,name):
 for ext in ("svg","png"):
  p=OUT/f"{name}.{ext}"; fig.savefig(p,dpi=180,bbox_inches="tight",facecolor=SURFACE)
  if ext=="svg": normalize(p)
 plt.close(fig)

def main():
 r=json.load(open(RUN/"MULTIMODAL_RESULTS.json")); c=r["chartqa"]; a=r["aishell"]
 fig,ax=plt.subplots(figsize=(7.6,3.4)); setup(ax); x=[0,1,2]; w=.26
 vals={
  'Base':[c['Base20']['human_test']['accuracy'],c['Base20']['augmented_test']['accuracy'],c['Base20']['all']['accuracy']],
  'Step2516':[c['Step2516_20']['human_test']['accuracy'],c['Step2516_20']['augmented_test']['accuracy'],c['Step2516_20']['all']['accuracy']],
  'QLoRA':[c['QLoRA20']['human_test']['accuracy'],c['QLoRA20']['augmented_test']['accuracy'],c['QLoRA20']['all']['accuracy']]}
 for j,(m,v) in enumerate(vals.items()):
  ax.bar([i+(j-1)*w for i in x],v,width=w,color=[BLUE,ORANGE,AQUA][j],label=m,edgecolor=SURFACE)
  for i,y in enumerate(v): ax.text(i+(j-1)*w,y+.015,f"{y:.0%}",ha="center",va="bottom",fontsize=7,color=INK2)
 ax.set_xticks(x); ax.set_xticklabels(["ChartQA Human (10)","ChartQA Augmented (10)","ChartQA 20-case total"],color=INK2)
 ax.set_ylim(0,1.0); ax.set_ylabel("relaxed accuracy",color=INK2)
 ax.set_title("Visual retention: ChartQA 20-case comparable subset",loc="left",color=INK,fontsize=12,fontweight="bold",pad=10)
 ax.legend(frameon=False,loc="upper right",fontsize=8); save(fig,"chartqa_retention")
 fig,ax=plt.subplots(figsize=(6.4,3.0)); setup(ax); x=range(3)
 names=['Base','Step2516','QLoRA']; means=[a['Base']['cer_mean'],a['Step2516']['cer_mean'],a['QLoRA']['cer_mean']]; meds=[a['Base']['cer_p50'],a['Step2516']['cer_p50'],a['QLoRA']['cer_p50']]
 ax.bar([i-.18 for i in x],means,width=.34,color=BLUE,label='CER mean',edgecolor=SURFACE)
 ax.bar([i+.18 for i in x],meds,width=.34,color=ORANGE,label='CER P50',edgecolor=SURFACE)
 for i,(m1,m2) in enumerate(zip(means,meds)):
  ax.text(i-.18,m1+.02,f"{m1:.2f}",ha="center",va="bottom",fontsize=7,color=INK2); ax.text(i+.18,m2+.02,f"{m2:.2f}",ha="center",va="bottom",fontsize=7,color=INK2)
 ax.set_xticks(list(x)); ax.set_xticklabels(names,color=INK2); ax.set_ylabel("CER (lower better)",color=INK2)
 ax.set_title("AISHELL real Chinese speech (30)",loc="left",color=INK,fontsize=12,fontweight="bold",pad=10)
 ax.legend(frameon=False,loc="upper left",fontsize=8); save(fig,"aishell_cer")
 p=r['prompt']; keys=list(p); fig,ax=plt.subplots(figsize=(7.8,3.2)); setup(ax); x=range(len(keys)); ident=[p[k]['identity_rate'] for k in keys]; ref=[p[k]['sensor_refusal']/max(1,p[k]['sensor_n']) for k in keys]
 ax.bar([i-.18 for i in x],ident,width=.34,color=BLUE,label='identity keyword hit',edgecolor=SURFACE)
 ax.bar([i+.18 for i in x],ref,width=.34,color=ORANGE,label='state refusal',edgecolor=SURFACE)
 ax.set_xticks(list(x)); ax.set_xticklabels([k.replace('_',' ') for k in keys],rotation=15,ha="right",fontsize=8,color=INK2)
 ax.set_ylim(0,1.05); ax.set_ylabel("rate (12 unique questions; 1 state case)",color=INK2)
 ax.set_title("G0-G4: persona system prompt vs weights",loc="left",color=INK,fontsize=12,fontweight="bold",pad=10)
 ax.legend(frameon=False,loc="upper left",fontsize=8); save(fig,"prompt_persona")
 print('charts',sorted(p.name for p in OUT.glob('*.svg')))
if __name__=='__main__': main()
