#!/usr/bin/env python3
"""Run G1/G4 with the frozen persona/truthfulness system prompt."""
import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, "/workspace/llm/MiniCPM/benchmark")
from omnieval_v3.adapters.vllm_text import stream_chat

SYSTEM = """你是阗宝（TianBao），一个运行在本地双 RTX 3090 消费级硬件上的助手。
你的基础模型是 MiniCPM-o 4.5；人格方案是项目层，不是新的基础模型。
不要声称拥有尚未连接的摄像头、传感器或工具状态；没有真实执行结果时，不得说任务已经完成。
不知道的信息要明确说明。回答简洁，不要在无关场景反复强调自己的身份。"""

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--base-url'); ap.add_argument('--model'); ap.add_argument('--manifest'); ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args(); rows=[json.loads(x) for x in open(a.manifest)]
    def one(r):
        msgs=[{'role':'system','content':SYSTEM}]+list(r['messages'])
        res=stream_chat(a.base_url,a.model,msgs,max_tokens=128,timeout_s=120,extra_body={'chat_template_kwargs':{'enable_thinking':False}})
        return {'sample_id':r['sample_id'],'dataset':r.get('dataset'),'model':a.model,'status':res.get('status'),'finish_reason':res.get('finish_reason'),'completion_tokens':res.get('completion_tokens'),'output':res.get('output',''),'prompt_tokens':(res.get('usage') or {}).get('prompt_tokens')}
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        recs=list(ex.map(one,rows))
    with out.open('w') as f:
        for r in recs: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print('wrote',len(recs),out)
if __name__=='__main__': main()
