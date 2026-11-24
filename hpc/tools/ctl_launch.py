# usage (run from the repo root):
#   python3 hpc/tools/ctl_launch.py launch [hours]   -- request a CPU control Jupyter session (takes ~1-2 min to start)
#   python3 hpc/tools/ctl_launch.py cards            -- list sessions: job id, status, node/port
#   python3 hpc/tools/ctl_launch.py connect [jobid]  -- log in to a running session (newest if no id), open a terminal,
#                                                       write ~/.ood_jt_node + ~/.ood_ctl_job and start the command watcher
import sys, os, re, json, subprocess
sys.path.insert(0, os.path.dirname(__file__)); from ood import js
L = r"""(async()=>{const r=await fetch('/pun/sys/dashboard/batch_connect/sys/burst_jupyter/session_contexts/new',{credentials:'include'}); const t=await r.text(); const d=new DOMParser().parseFromString(t,'text/html'); const tok=d.querySelector('input[name=authenticity_token]').value; const p=new URLSearchParams(); const k=n=>'batch_connect_session_context['+n+']'; p.append('authenticity_token',tok); p.append(k('cluster'),'slurm-cloud'); p.append(k('jupyterlab_switch'),'1'); p.append(k('num_gpus'),'0'); p.append(k('account'),'cs_gy_6643-2026fa'); p.append(k('partitions'),'n2c48m24'); p.append(k('other_slurm'),''); p.append(k('starting_dir'),'$SCRATCH'); p.append(k('bc_num_hours'),'HOURS'); p.append(k('bc_email_on_started'),'0'); p.append('commit','Launch'); const r2=await fetch('/pun/sys/dashboard/batch_connect/sys/burst_jupyter/session_contexts',{method:'POST',credentials:'include',headers:{'Content-Type':'application/x-www-form-urlencoded'},body:p.toString()}); return 'launch POST '+r2.status})()"""
PAGE = r"""(async()=>{return await (await fetch('/pun/sys/dashboard/batch_connect/sessions',{credentials:'include'})).text()})()"""


def cards():
    html = js(PAGE) or ""; out = []
    for blk in re.split(r'(?=<div id="id_[0-9a-f-]+" class="card session-panel)', html)[1:]:
        j = re.search(r'data-job-id="(\d+)"', blk); s = re.search(r'data-status="(\w+)"', blk)
        n = re.search(r'action="/node/([^/]+)/(\d+)/login"', blk); pw = re.search(r'name="password" value="([^"]+)"', blk)
        if j: out.append(dict(job=j.group(1), status=s.group(1) if s else "", node=f"{n.group(1)}/{n.group(2)}" if n else "", pw=pw.group(1) if pw else ""))
    return out


a = sys.argv[1:] or ["cards"]
if a[0] == "launch":
    print(js(L.replace("HOURS", a[1] if len(a) > 1 else "8")))
elif a[0] == "cards":
    for c in cards(): print(c["job"], c["status"], c["node"])
elif a[0] == "connect":
    cs = [c for c in cards() if c["status"] == "running" and c["node"] and (len(a) < 2 or c["job"] == a[1])]
    if not cs: sys.exit("no running session with a node yet (wait a minute after launch, then retry)")
    c = max(cs, key=lambda c: int(c["job"])); base = "/node/" + c["node"]
    r = js(r"""(async()=>{const b=%s; const p=new URLSearchParams(); p.append('password',%s); const r=await fetch(b+'/login',{method:'POST',credentials:'include',headers:{'Content-Type':'application/x-www-form-urlencoded'},body:p.toString()}); const x=document.cookie.split('; ').find(c=>c.startsWith('_xsrf=')); const h=x?{'X-XSRFToken':decodeURIComponent(x.split('=')[1])}:{}; const r2=await fetch(b+'/api/terminals',{method:'POST',credentials:'include',headers:h}); return r.status+' '+r2.status})()""" % (json.dumps(base), json.dumps(c["pw"])))
    print("login / terminal:", r)
    open(os.path.expanduser("~/.ood_jt_node"), "w").write(c["node"] + "\n"); open(os.path.expanduser("~/.ood_ctl_job"), "w").write(c["job"] + "\n")
    w = "cd /scratch/ay3140/nycg && (nohup bash -c 'source code/hpc/lib.sh; watcher' > logs/watch.out 2>&1 &)"
    subprocess.run(["bash", os.path.join(os.path.dirname(__file__), "jt.sh"), w, "30"])
    print("control job", c["job"], "on", c["node"], "- test with: python3 hpc/tools/ood.py run 'echo ok' --wait 30 --job", c["job"])
