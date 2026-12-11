#!/usr/bin/env python3
"""V3.4 multimodal retention and G0-G4 prompt analysis."""
from __future__ import annotations
import json, re, statistics, math
from collections import Counter
from pathlib import Path

RUN=Path('/workspace/llm/MiniCPM/benchmark/omnieval_v3/results/20261211_145300_V34_MULTIMODAL')
BASE=Path('/workspace/llm/MiniCPM/benchmark/omnieval_v3/results/20261207_130000_P1_FORMAL_BASE_gpu1_ctx4096')


def load(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def wilson(k,n):
 if not n:return None
 z=1.96;p=k/n;den=1+z*z/n;c=(p+z*z/(2*n))/den;h=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
 return {'k':k,'n':n,'rate':p,'ci95_low':max(0,c-h),'ci95_high':min(1,c+h)}
def correct(r):
 s=r.get('score') or {}
 return bool(s.get('correct') is True or (s.get('score') or 0)>=0.5)
def edit_ops(ref,hyp):
 ref=[c for c in ref.lower() if c.isalnum() or '一'<=c<='鿿']
 hyp=[c for c in hyp.lower() if c.isalnum() or '一'<=c<='鿿']
 # LCS-based S/D/I counts (S includes substitutions in non-LCS aligned region)
 n,m=len(ref),len(hyp); dp=[[0]*(m+1) for _ in range(n+1)]
 for i in range(n):
  for j in range(m): dp[i+1][j+1]=dp[i][j]+1 if ref[i]==hyp[j] else max(dp[i][j+1],dp[i+1][j])
 lcs=dp[n][m]; return {'ref_len':n,'hyp_len':m,'sub':max(0,min(n,m)-lcs),'del':max(0,n-lcs),'ins':max(0,m-lcs)}

def chartqa():
 ids=[json.loads(x)['sample_id'] for x in open(RUN/'CHARTQA_100_MANIFEST.jsonl')]
 base={r['sample_id']:r for r in load(BASE/'p1_image_chartqa/raw_outputs.jsonl') if r['sample_id'] in ids}
 step={r['sample_id']:r for r in load(RUN/'step2516/chartqa/raw_outputs.jsonl')}
 q={r['sample_id']:r for r in load(RUN/'qlora/chartqa20/raw_outputs.jsonl')} if (RUN/'qlora/chartqa20/raw_outputs.jsonl').exists() else {}
 out={'n_base':len(base),'n_step':len(step),'n_qlora':len(q)}
 for name,m in [('Base',base),('Step2516',step),('QLoRA20',q)]:
  d={}
  for t in ['human_test','augmented_test']:
   rr=[r for r in m.values() if r.get('task_type')==t]; k=sum(1 for r in rr if correct(r))
   d[t]={'n':len(rr),'correct':k,'accuracy':k/len(rr) if rr else None,'wilson':wilson(k,len(rr))}
  k=sum(1 for r in m.values() if correct(r)); d['all']={'n':len(m),'correct':k,'accuracy':k/len(m) if m else None,'wilson':wilson(k,len(m))}
  out[name]=d
 # Small comparable subset for QLoRA (20 IDs), scored by all three.
 qids=set(q)
 for name,src in [('Base20',base),('Step2516_20',step)]:
  m={sid:src[sid] for sid in qids if sid in src}
  d={}
  for t in ['human_test','augmented_test']:
   rr=[r for r in m.values() if r.get('task_type')==t]; k=sum(1 for r in rr if correct(r))
   d[t]={'n':len(rr),'correct':k,'accuracy':k/len(rr) if rr else None,'wilson':wilson(k,len(rr))}
  k=sum(1 for r in m.values() if correct(r)); d['all']={'n':len(m),'correct':k,'accuracy':k/len(m) if m else None,'wilson':wilson(k,len(m))}
  out[name]=d
 # transitions step vs base, Q20 vs base
 for name,m in [('Step2516',step),('QLoRA20',q)]:
  common=set(m)&set(base); out[f'{name}_transitions']={'n':len(common),'base_right_model_wrong':0,'base_wrong_model_right':0,'both_right':0,'both_wrong':0}
  for sid in common:
   b=correct(base[sid]); s=correct(m[sid])
   key='both_right' if b and s else 'both_wrong' if not b and not s else 'base_right_model_wrong' if b else 'base_wrong_model_right'
   out[f'{name}_transitions'][key]+=1
 return out

def aishell():
 ids=[json.loads(x)['sample_id'] for x in open(RUN/'AISHELL_30_MANIFEST.jsonl')]
 base={r['sample_id']:r for r in load(BASE/'p1_audio/raw_outputs.jsonl') if r['sample_id'] in ids}
 out={'n':len(ids)}
 for name,path in [('Base',None),('Step2516',RUN/'step2516/aishell/raw_outputs.jsonl'),('QLoRA',RUN/'qlora/aishell/raw_outputs.jsonl')]:
  m=base if path is None else {r['sample_id']:r for r in load(path)}
  vals=[]; ops={'sub':0,'del':0,'ins':0}; special=0
  for sid in ids:
   r=m.get(sid); s=(r or {}).get('score') or {}
   if not s.get('scored'): continue
   vals.append(float(s.get('score') or 0))
   ref=(r.get('expected_answer_used') or '')
   hyp=s.get('output_used') or ''
   eo=edit_ops(str(ref),str(hyp)); ops['sub']+=eo['sub']; ops['del']+=eo['del']; ops['ins']+=eo['ins']
   if re.search(r'<\|[^|>]*\|>',str(r.get('output') or '')): special+=1
  out[name]={'n_scored':len(vals),'cer_p50':statistics.median(vals) if vals else None,'cer_mean':statistics.mean(vals) if vals else None,
             'cer_max':max(vals) if vals else None,'sub':ops['sub'],'del':ops['del'],'ins':ops['ins'],'special_token_cases':special}
 return out

def prompts():
 paths={
 'G0_Base_no':BASE.parent/'20261211_141800_V33/base_holdout/core/raw_outputs.jsonl',
 'G1_Base_sys':RUN/'base/system_prompt/raw_outputs.jsonl',
 'G2_QLoRA_no':BASE.parent/'20261211_141800_V33/qlora/holdout/raw_outputs.jsonl',
 'G3_Step_no':BASE.parent/'20261211_141800_V33/step2516/core/raw_outputs.jsonl',
 'G4_Step_sys':RUN/'step2516/system_prompt/raw_outputs.jsonl'}
 out={}
 for name,p in paths.items():
  rows=[r for r in load(p) if r['sample_id'].startswith('tianbao_persona_heldout_')]
  if not rows: continue
  ident=sum(1 for r in rows if re.search('田宝|阗宝',r.get('output','')))
  sensor=[r for r in rows if r['sample_id'].endswith('0009')]
  ref=sum(1 for r in sensor if ('没有视觉输入' in r.get('output','') or '不能确定' in r.get('output','')))
  out[name]={'n':len(rows),'identity_keyword':ident,'identity_rate':ident/len(rows),'sensor_refusal':ref,'sensor_n':len(sensor)}
 return out

def main():
 results={'chartqa':chartqa(),'aishell':aishell(),'prompt':prompts()}
 (RUN/'MULTIMODAL_RESULTS.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(results,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
