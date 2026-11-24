#!/usr/bin/env python3
"""Drive the NYU Cloud Bursting cluster through the Open OnDemand portal (the only way in: no SSH route).

Needs the NYU VPN up and a signed-in OOD dashboard page open in Orca's built-in browser (tab id in ~/.ood_tab,
or pass OOD_TAB). Everything goes through `orca eval` fetch() calls against the portal's file API:

  ood.py put <local> <remote>            write a text file (<= ~300 KB) to the cluster
  ood.py get <remote> [local] [--tail N] read a text file (prints it, or saves to <local>)
  ood.py getbin <remote> <local>         download a binary file (npz, up to a few tens of MB)
  ood.py ls <remote_dir>                 list a directory (name, size, mtime)
  ood.py jobs                            the Active Jobs table
  ood.py run "<shell command>" [--wait S]  run a command on the cluster via the inbox watcher (see watcher.sh):
                                         drops a script in $ROOT/inbox, waits for $ROOT/outbox/<id>.log, prints it

The inbox watcher runs inside every GPU job we submit (and in hpc/watcher.sbatch), so `run` works whenever one of
our jobs is alive. Without a watcher, `run` times out and says so.
"""
import json, os, subprocess, sys, time, re, uuid

ROOT = "/scratch/ay3140/nycg"
BASE = "https://ood.burst.hpc.nyu.edu"
FS = "/pun/sys/dashboard/files/fs/"
TAB_FILE = os.path.expanduser("~/.ood_tab")


def tab():
    t = os.environ.get("OOD_TAB") or (open(TAB_FILE).read().strip() if os.path.exists(TAB_FILE) else "")
    if not t: sys.exit("no OOD tab id: set OOD_TAB or write it to ~/.ood_tab")
    return t


def orca(*args, timeout=120):
    r = subprocess.run(["orca", *args, "--json"], capture_output=True, text=True, timeout=timeout, cwd=os.path.expanduser("~"))
    try: return json.loads(r.stdout)
    except Exception: return {"ok": False, "error": {"message": (r.stdout + r.stderr)[-500:]}}


def js(expr, retries=3):
    """Evaluate a JS expression on the dashboard tab; re-open the dashboard once if the session cookie expired."""
    last = None
    for attempt in range(retries):
        d = orca("eval", "--page", tab(), "--expression", expr)
        if d.get("ok"):
            res = d.get("result", {}).get("result")
            if not (isinstance(res, str) and res.startswith("__HTTP_401")): return res
            last = res
        else: last = d.get("error", {}).get("message", str(d))
        orca("goto", "--page", tab(), "--url", BASE + FS + ROOT); time.sleep(4)      # refresh the session, then retry
    sys.exit(f"OOD call failed after {retries} tries: {str(last)[:300]}")


def put(local, remote):
    body = open(local, encoding="utf-8").read()
    expr = ("(async()=>{const t=document.querySelector('meta[name=csrf-token]').content;"
            f"const r=await fetch({json.dumps(FS + remote)},{{method:'PUT',headers:{{'X-CSRF-Token':t,'Content-Type':'text/plain'}},body:{json.dumps(body)}}});"
            "if(r.status==401) return '__HTTP_401';"
            f"const g=await fetch({json.dumps(FS + remote)}+'?download=1').then(x=>x.text());"
            "return r.status+' '+g.length})()")
    res = js(expr); status, n = res.split()
    ok = status == "200" and int(n) == len(body)
    print(f"put {remote}: HTTP {status}, {n} chars on cluster, {len(body)} local -> {'OK' if ok else 'MISMATCH'}")
    return ok


def put_text(text, remote):
    tmp = f"/tmp/ood_put_{uuid.uuid4().hex}.txt"; open(tmp, "w", encoding="utf-8").write(text)
    try: return put(tmp, remote)
    finally: os.remove(tmp)


def get(remote, tail=None):
    cut = f".slice(-{int(tail)})" if tail else ""
    expr = (f"fetch({json.dumps(FS + remote)}+'?download=1').then(r=>r.status==401?'__HTTP_401':"
            f"((r.ok&&!(r.headers.get('content-type')||'').includes('html'))?r.text().then(t=>'OK'+t{cut}):'ER'+r.status))")
    res = js(expr)
    return res[2:] if res.startswith("OK") else None


def get_bin(remote, local):
    """Binary download (npz ...) through the file API as base64. The server ignores Range, so the whole file comes in one
    piece: fine up to a few tens of MB."""
    import base64
    expr = (f"(async()=>{{const r=await fetch({json.dumps(FS + remote)}+'?download=1');"
            "if(r.status==401) return '__HTTP_401'; if(!r.ok) return 'ER'+r.status;"
            "const b=new Uint8Array(await r.arrayBuffer()); let s=''; const C=0x8000;"
            "for(let i=0;i<b.length;i+=C) s+=String.fromCharCode.apply(null,b.subarray(i,i+C)); return 'OK'+btoa(s)})()")
    res = js(expr)
    if not res.startswith("OK"): return None
    data = base64.b64decode(res[2:]); open(local, "wb").write(data); return len(data)


def ls(remote):
    expr = (f"fetch({json.dumps(FS + remote)},{{headers:{{Accept:'application/json'}}}}).then(r=>r.status==401?'__HTTP_401':"
            "(r.ok?r.json().then(j=>JSON.stringify(j.files.map(f=>[f.name,f.type,f.size,f.modified_at]))):'ER'+r.status))")
    res = js(expr)
    return None if res.startswith("ER") else json.loads(res)


def jobs():
    orca("goto", "--page", tab(), "--url", BASE + "/pun/sys/dashboard/activejobs"); time.sleep(7)
    d = orca("exec", "--page", tab(), "--command", "read")
    c = re.sub(r"\s+", " ", d.get("result", {}).get("content", ""))
    rows = re.findall(r"(\d{5,})(\S+?)ay3140(\S+?)(\d\d:\d\d:\d\d)(\S+?)(Queued|Running|Completed|Held|Suspended|Undetermined)slurm-cloud", c)
    orca("goto", "--page", tab(), "--url", BASE + FS + ROOT)
    return [dict(id=r[0], name=r[1], account=r[2], time=r[3], partition=r[4], state=r[5]) for r in rows]


def run(cmd, wait=120, quiet=False, lite=False, job=None):
    """lite=True names the file *.lite.sh so the small CPU watcher may take it too (light commands only).
    job=<slurm job id>: only that job's watcher runs it (file <id>.t<job>.cmd)."""
    cid = time.strftime("%H%M%S") + "_" + uuid.uuid4().hex[:6] + (".lite" if lite else "")
    script = f"#!/bin/bash\ncd {ROOT}\nsource {ROOT}/code/hpc/lib.sh\n{cmd}\n"
    fname = f"{cid}.t{job}.cmd" if job else f"{cid}.sh"
    if not put_text(script, f"{ROOT}/inbox/{fname}"): sys.exit("could not write the command file")
    t0 = time.time()
    while time.time() - t0 < wait:
        time.sleep(4)
        out = get(f"{ROOT}/outbox/{cid}.log")
        if out is not None and "\n__exit " in "\n" + out:
            if not quiet: print(out.rstrip())
            return out
    print(f"[no watcher answered within {wait}s; command file {cid}.sh is still in inbox/ or running]")
    return None


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    if a[0] == "put": sys.exit(0 if put(a[1], a[2]) else 1)
    elif a[0] == "get":
        tail = int(a[a.index("--tail") + 1]) if "--tail" in a else None
        rest = [x for i, x in enumerate(a[1:]) if x != "--tail" and (i == 0 or a[i] != "--tail")]
        t = get(rest[0], tail)
        if t is None: sys.exit(f"not found / not readable: {rest[0]}")
        if len(rest) > 1: open(rest[1], "w").write(t); print(f"saved {len(t)} chars to {rest[1]}")
        else: print(t.rstrip())
    elif a[0] == "getbin":
        n = get_bin(a[1], a[2]); print(f"saved {n} bytes to {a[2]}" if n else "not found"); sys.exit(0 if n else 1)
    elif a[0] == "ls":
        fl = ls(a[1])
        if fl is None: sys.exit("not found")
        for n, ty, sz, mt in fl: print(f"{'d' if ty == 'd' else '-'} {sz if sz is not None else '':>12} {time.strftime('%m-%d %H:%M', time.localtime(mt))} {n}")
    elif a[0] == "jobs":
        for j in jobs(): print(j["id"], j["name"], j["partition"], j["state"], j["time"])
    elif a[0] == "run":
        w = int(a[a.index("--wait") + 1]) if "--wait" in a else 120
        run(a[1], w, lite="--lite" in a, job=a[a.index("--job") + 1] if "--job" in a else None)
    else: sys.exit(__doc__)
