"""Register the first-idle-card job for a Shanghai calendar day without acquiring a GPU."""
import argparse
from datetime import date, datetime
import json
from pathlib import Path
import shlex
import subprocess
from zoneinfo import ZoneInfo

from scripts.formal_schedule import acquire, atomic
from scripts.formal_worker import ROOT


def register(day, out):
    if day <= datetime.now(ZoneInfo("Asia/Shanghai")).date():
        raise ValueError("The scheduled date must be in the future")
    zone = Path("/etc/localtime").resolve()
    if str(zone) != "/usr/share/zoneinfo/Asia/Shanghai":
        raise RuntimeError(f"Host cron timezone is {zone}")
    out = out.resolve()
    if not out.is_relative_to(ROOT/"runs/phase3") or out == ROOT/"runs/phase3":
        raise ValueError("Schedule output must be a run under runs/phase3")
    out.mkdir(parents=True, exist_ok=True)
    path = ROOT/".cache/phase3-crontab.lock"
    lock = acquire(path)
    if not lock:
        raise RuntimeError("Phase 3 registration is already in progress")
    marker = "# looped-rent phase3 " + str(day)
    command = "cd " + shlex.quote(str(ROOT)) + " && /usr/bin/python3 -u -m experiments.phase3.schedule "
    command += shlex.join(["--date",str(day),"--out",str(out)])
    command += " >> " + shlex.quote(str(out/"cron.log")) + " 2>&1"
    if "%" in command or "\n" in command:
        raise ValueError("Incompatible path for cron")
    line = f"0 0 {day.day} {day.month} * {command} {marker}"
    with lock:
        current = subprocess.run(["crontab","-l"],text=True,capture_output=True)
        if current.returncode and "no crontab for" not in current.stderr:
            current.check_returncode()
        rows = current.stdout.splitlines()
        entries = [x for x in rows if x.endswith(marker)]
        if entries and entries != [line]:
            raise ValueError(f"Conflicting Phase 3 entry for {day}")
        if not entries:
            subprocess.run(["crontab","-"],text=True,input="\n".join(rows + [line])+"\n",check=True)
        verified = subprocess.check_output(["crontab","-l"],text=True).splitlines()
        if verified.count(line) != 1:
            raise RuntimeError("Exact cron entry could not be verified")
        receipt = dict(schedule_date=str(day), earliest_local="00:00", timezone="Asia/Shanghai",
                       gpu_policy="first idle project H100 with UUID lock; TP1", cron_entry=line)
        atomic(out/"registration.json",receipt)
    return receipt


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("date",type=date.fromisoformat)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(register(args.date,args.out)))
