#!/usr/bin/env python3
"""Concurrent media runner using the frozen V3 media prompt/scorer."""
import argparse,json,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path('/workspace/llm/MiniCPM/benchmark')
sys.path.insert(0,str(ROOT))
from omnieval_v3.adapters.vllm_text import stream_chat
from omnieval_v3.core.manifest import MediaResolver
from omnieval_v3.suites.run_p1_formal_media import build_messages, resolve_payload
from omnieval_v3.suites.formal_common import score_media_row, strip_think

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--kind',required=True); ap.add_argument('--manifest',required=True); ap.add_argument('--out',required=True); ap.add_argument('--base-url',required=True); ap.add_argument('--model',required=True); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--max-tokens',type=int,default=256)
 a=ap.parse_args(); rows=[json.loads(x) for x in open(a.manifest)]; res=MediaResolver(ROOT/'datasets')
 prepared=[]
 for r in rows:
  payload,src=resolve_payload(res,r,25*1024*1024); msgs,aug=build_messages(r,a.kind,payload); prepared.append((r,msgs,len(payload)))
 def one(item):
  r,msgs,n=item; out=stream_chat(a.base_url,a.model,msgs,max_tokens=a.max_tokens,timeout_s=600,extra_body={'chat_template_kwargs':{'enable_thinking':False}})
  raw=out.get('output','') or ''; clean,think=strip_think(raw)
  try: score=score_media_row(r,clean)
  except Exception as e: score={'scored':False,'metric':'scorer_error','score':None,'correct':None,'error':str(e)}
  return {'sample_id':r['sample_id'],'dataset':r.get('dataset'),'task_type':r.get('task_type'),'kind':a.kind,'status':out.get('status'),'error':out.get('error'),'media_bytes':n,'ttft_visible_ms':out.get('ttft_visible_ms'),'tpot_usage_proxy_ms':out.get('tpot_usage_proxy_ms'),'e2e_last_text_ms':out.get('e2e_last_text_ms'),'finish_reason':out.get('finish_reason'),'completion_tokens':out.get('completion_tokens'),'usage':out.get('usage'),'had_think':think,'output':raw[:8000],'scored_output':clean[:8000],'score':score}
 with ThreadPoolExecutor(max_workers=a.workers) as ex: recs=list(ex.map(one,prepared))
 p=Path(a.out); p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w') as f:
  for r in recs: f.write(json.dumps(r,ensure_ascii=False)+'\n')
 print('wrote',len(recs),p); print('scored',sum(1 for r in recs if (r.get('score') or {}).get('scored')))
if __name__=='__main__': main()
