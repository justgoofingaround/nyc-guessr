#!/bin/bash
# usage: jt.sh "<shell command>" [timeout_s]  -> runs in Jupyter terminal 1 of the OOD session, prints output
NODE="${JT_NODE:-$(cat ~/.ood_jt_node)}"; PAGE="${JT_PAGE:-$(cat ~/.ood_tab)}"   # host/port of the running OOD Jupyter session; any signed-in OOD tab
CMD="$1"; T="${2:-60}"
JS=$(python3 - "$CMD" "$T" "$NODE" <<'PY'
import json,sys
cmd,t,node=sys.argv[1],int(sys.argv[2]),sys.argv[3]
print("""(async()=>{
 const cmd=%s, T=%d*1000, mark='__DONE_'+Math.random().toString(36).slice(2)+'__';
 return await new Promise(res=>{
  const ws=new WebSocket('wss://'+location.host+'/node/%s/terminals/websocket/1');
  let out='';
  const fin=(why)=>{try{ws.close()}catch(e){}; res(why+'\\n'+out.replace(/\\x1b\\[[0-9;?]*[A-Za-z]/g,'').replace(/\\x1b\\][^\\x07]*\\x07/g,'').replace(/\\r/g,''))};
  const timer=setTimeout(()=>fin('[TIMEOUT]'),T);
  ws.onmessage=e=>{const m=JSON.parse(e.data); if(m[0]==='stdout'){out+=m[1]; if(out.includes(mark+' rc=')){clearTimeout(timer); fin('[OK]')}}};
  ws.onopen=()=>ws.send(JSON.stringify(['stdin', cmd+'; echo '+mark.slice(0,7)+'""'+mark.slice(7)+' rc=$?\\r']));
  ws.onerror=()=>fin('[WSERROR]');
 });
})()""" % (json.dumps(cmd), t, node))
PY
)
cd ~ && orca eval --page "$PAGE" --expression "$JS" --json 2>/dev/null | python3 -c '
import json,sys
d=json.load(sys.stdin); r=str(d.get("result",{}).get("result", d))
i=r.rfind("echo __DONE_\"\"")
print(r.split("\n")[0]); print(r[r.find("\n",i)+1:] if i>=0 else r)'
