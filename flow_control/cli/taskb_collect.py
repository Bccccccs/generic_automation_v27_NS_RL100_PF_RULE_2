"""先采数后整理；只复用经过逐行核验的结果和有保存索引的断点。"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

import yaml

from flow_control.cli.taskb_prepare import ROOT, dump
from flow_control.cli.taskb_sequence import validate_raw


def schedule(path):
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


_COMPLETE_CACHE = {}


def complete(case, *, hash_snapshot=True):
    try:
        paths=[case / 'input/actuation_schedule.csv', case / 'raw_star/timeseries.csv',
               case / 'raw_star/flow_control_result.sim', case / 'raw_star/gpu_execution.json']
        signature=(hash_snapshot, tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths))
        if signature in _COMPLETE_CACHE:
            return _COMPLETE_CACHE[signature]
        _, rows = schedule(paths[0])
        result=validate_raw(case, len(rows), float(rows[-1]['t_end']), hash_snapshot=hash_snapshot)
        _COMPLETE_CACHE[signature]=result
        return result
    except (OSError, ValueError, KeyError, IndexError):
        return None


def sources(original, batch, out):
    result = [original]
    roots = [batch, out / 'cases']
    roots.extend(p / 'cases' for p in sorted(batch.parent.glob('taskB_collect_*')) if p != out)
    for root in dict.fromkeys(roots):
        if not root.exists():
            continue
        for p in sorted(root.iterdir()):
            if p == original or not p.is_dir():
                continue
            for name in ('watchdog_lineage.json', 'collection_lineage.json'):
                lineage = p / name
                if lineage.is_file():
                    data = json.loads(lineage.read_text())
                    if Path(data['original_case']).resolve() == original.resolve():
                        result.append(p)
                    break
    return result


def latest_checkpoint(cases):
    found = []
    for case in cases:
        index = case / 'raw_star/checkpoints/checkpoint_index.csv'
        if not index.is_file():
            continue
        _, rows = schedule(index)
        for row in rows:
            p = index.parent / row['file']
            if (p.is_file() and p.stat().st_size == int(row['size_bytes'])
                    and p.stat().st_size > 1_000_000):
                found.append((float(row['physical_time']), p.resolve(), case))
    return max(found, key=lambda x: x[0]) if found else None


def context_command(case):
    text = f'source {shlex.quote(str(case / "command_context.env"))}; '
    text += 'printf "%s\\0" "$CCM_PYTHON" "$REPO/scripts/workflow.py" ccm "${COMMON[@]}"'
    r = subprocess.run(['bash', '-c', text], capture_output=True, check=True)
    return [x.decode() for x in r.stdout.split(b'\0') if x]


def replace(cmd, flag, value):
    cmd[cmd.index(flag) + 1] = str(value)


def ready(power):
    r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                       capture_output=True, text=True, timeout=20)
    if r.returncode or r.stdout.strip():
        return False, 'GPU仍有计算进程；不会终止其他用户进程'
    r = subprocess.run(['nvidia-smi', '--query-gpu=power.limit', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True, timeout=20)
    limits = [float(x) for x in r.stdout.splitlines()] if not r.returncode else []
    if len(limits) != 2 or any(abs(x - power) > 0.5 for x in limits):
        return False, f'等待两卡功耗上限为{power}W，当前{limits}'
    return True, ''


def prepare_segment(original, cases, destination):
    fields, rows = schedule(original / 'input/actuation_schedule.csv')
    cp = latest_checkpoint(cases)
    start = float(rows[0]['t_start'])
    restart = cp[0] if cp else start
    remaining = [r for r in rows if float(r['t_start']) >= restart - 1e-8]
    if not remaining or abs(float(remaining[0]['t_start']) - restart) > 1e-8:
        raise ValueError('checkpoint不在动作时间边界内')
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'input').mkdir()
    target = destination / 'input/actuation_schedule.csv'
    with target.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(remaining)
    cmd = context_command(original)
    replace(cmd, '--schedule', target)
    if cp:
        replace(cmd, '--sim', cp[1])
    cmd += ['--checkpoint-interval', '0.1', '--out', str(destination / 'raw_star'), '--execution-mode', 'run']
    lineage = dict(original_case=str(original), restart_time=restart,
                   target_end=float(rows[-1]['t_end']), checkpoint=str(cp[1]) if cp else None,
                   checkpoint_source=str(cp[2]) if cp else None, command=cmd)
    dump(destination / 'collection_lineage.json', lineage)
    (destination / 'command_context.env').write_text('REPO=' + shlex.quote(str(ROOT)) + '\nCASE=' + shlex.quote(str(destination)) + '\nCCM_PYTHON=' + shlex.quote(sys.executable) + '\nCOMMON=(' + shlex.join(cmd[3:-4]) + ')\n')
    (destination / 'COMMANDS.md').write_text('# 运行与监控\n\n实际启动命令（已由队列执行，不要重复运行）：\n```bash\n' + shlex.join(cmd) + '\n```\n\n只读监控：\n```bash\n' + shlex.join([sys.executable, str(ROOT / 'scripts/workflow.py'), 'ccm-monitor', '--out', str(destination), '--once']) + '\n```\n')
    (destination / 'AGENT_HANDOFF.md').write_text('# 交接\n- 用户授权：降功耗、先采数后整理；复用已完成结果，断点续算。\n- 来源与命令见 collection_lineage.json；失败停止，无自动GPU重置。\n')
    return cmd


def merge_rows(original, cases, target):
    """同一时间点优先使用重启时间更晚的分段；逐步校验完整覆盖与实际流量。"""
    _, commands = schedule(original / 'input/actuation_schedule.csv')
    values = {}; owners = {}; fields = None
    def start(case):
        _, rows = schedule(case / 'input/actuation_schedule.csv')
        return float(rows[0]['t_start'])
    for case in sorted(cases, key=lambda p: (start(p),
            (p/'raw_star/timeseries.csv').stat().st_mtime_ns if (p/'raw_star/timeseries.csv').exists() else 0)):
        p = case / 'raw_star/timeseries.csv'
        if not p.is_file():
            continue
        names, rows = schedule(p)
        if fields is not None and names != fields:
            raise ValueError('分段CSV列不一致')
        fields = names
        for row in rows:
            key = round(float(row['physical_time']), 8)
            values[key] = row; owners[key] = str(p)
    selected = []
    for command in commands:
        t = float(command['t_end']); key = round(t, 8)
        if key not in values:
            raise ValueError(f'合并数据缺步: {t}')
        row = values[key]
        if not all(math.isfinite(float(x)) for x in row.values()):
            raise ValueError('合并数据含非有限数')
        dt = t - float(command['t_start'])
        if abs(float(row['physical_time']) - t) > 1e-8 or abs(float(row['solver_dt_s']) - dt) > 1e-10:
            raise ValueError('合并数据实际时间或步长不符')
        for j in range(1,25):
            q = float(command[f'cmd_massflow_{j:02d}'])
            if abs(float(row[f'cmd_massflow_{j:02d}'])-q) > 1e-8 or abs(-float(row[f'actual_massflow_{j:02d}'])-q) > max(1e-5,abs(q)*.01):
                raise ValueError('合并数据流量不符')
        for zone in ('S1L','S1R','S2L','S2R','S3L','S3R'):
            float(row[f'fc_load_{zone}'])
        selected.append(row)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(selected)
    return dict(rows=len(selected), end_time=float(commands[-1]['t_end']),
                sources=sorted(set(owners[round(float(c['t_end']),8)] for c in commands)),
                raw_integrity_passed=True, standard_quality_accepted=False,
                rl_ready=False, cfd_replacement_accepted=False)


def organize_collected(original, available, directory):
    """仅将合并CSV送入标准整理，历史monitor保留在来源目录，避免混入前缀数据。"""
    from flow_control.star_ingest.manifest_builder import finalize_manifest
    final = next((p for p in reversed(available) if complete(p, hash_snapshot=False)), None)
    if final is None:
        raise ValueError('缺少成功结束的最终分段')
    manifest_path = directory / 'packaging_manifest.yaml'
    raw = original / 'raw_star'
    if not (raw / 'case_manifest.preflight.yaml').is_file():
        raw = final / 'raw_star'
    # 模板与表面证据来自原始工况；续算链另行完整记录。
    finalize_manifest(preflight_path=raw / 'case_manifest.preflight.yaml',
        snapshot_path=raw / 'sim_template_snapshot.yaml', output_path=manifest_path,
        runtime_log_path=raw / 'starccm_flow_control.log')
    manifest = yaml.safe_load(manifest_path.read_text())
    # 不把失败运行的runtime状态伪装为整个拼接结果的运行状态。
    manifest.pop('runtime', None)
    manifest['taskB_collection'] = dict(original_case=str(original), final_segment=str(final),
        segment_manifests=[str(p / 'raw_star/case_manifest.yaml') for p in available],
        gpu_execution_confirmed=False, scientific_review_pending=True)
    manifest_path.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False))
    commands = [
        ['organize', '--input-dir', str(original / 'input'), '--star-output-dir', str(directory / 'merged_raw'),
         '--output-dir', str(directory / 'standard'), '--sample-ownership', 'embedded', '--manifest', str(manifest_path)],
        ['check', '--case-dir', str(directory / 'standard'), '--mode', 'ccm']]
    codes=[]
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with (directory / 'processing.log').open('x') as log:
        for args in commands:
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/workflow.py'), *args],
                cwd=directory, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env)
            codes.append(result.returncode)
            if args[0]=='organize' and result.returncode:
                break
    return dict(command_return_codes=codes, scientific_review_pending=True)


def package_passed(directory, original, expected_rows):
    try:
        packaging = json.loads((directory / 'packaging_result.json').read_text())
        integrity = json.loads((directory / 'integrity.json').read_text())
        quality = json.loads((directory / 'standard/quality_report.json').read_text())
        manifest = yaml.safe_load((directory / 'packaging_manifest.yaml').read_text())
        return (packaging['command_return_codes'] == [0, 0]
                and integrity['raw_integrity_passed'] is True
                and integrity['rows'] == quality['num_timeseries_rows'] == expected_rows
                and quality['run_success_flag'] is True
                and Path(manifest['taskB_collection']['original_case']).resolve() == original
                and (directory / 'merged_raw/timeseries.csv').stat().st_size > 0
                and (directory / 'standard/processed/timeseries.csv').stat().st_size > 0)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        return False


def organize_case(original, expected_rows, batch, out, previous_out):
    directory = out / 'collected' / original.name
    if previous_out is not None:
        previous = previous_out / 'collected' / original.name
        if package_passed(previous, original, expected_rows):
            directory.symlink_to(previous.resolve(), target_is_directory=True)
            return True

    available = sources(original, batch, out)
    directory.mkdir()
    report = merge_rows(original, available, directory / 'merged_raw/timeseries.csv')
    dump(directory / 'integrity.json', report)
    packaging = organize_collected(original, available, directory)
    dump(directory / 'packaging_result.json', packaging)
    if not package_passed(directory, original, expected_rows):
        raise ValueError(f'标准整理或质检未通过，退出码 {packaging["command_return_codes"]}')
    return False


def organize_batch(plan, originals, batch, out, previous_out, workers, state):
    if len({original.name for original in originals}) != len(originals):
        raise ValueError('整理计划含重复工况目录名')
    (out / 'collected').mkdir(exist_ok=True)
    total = len(originals)
    passed = reused = 0
    failures = {}
    state('ORGANIZING', cases=total, completed=0, passed=0, reused=0, failed=0, workers=workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {
            pool.submit(organize_case, original, item['audit']['rows'], batch, out, previous_out): original.name
            for item, original in zip(plan, originals)
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            case = futures[future]
            try:
                reused += int(future.result())
            except Exception as exc:
                failures[case] = str(exc)
                print('ORGANIZE_CASE_FAILED', case, str(exc), flush=True)
            else:
                passed += 1
            state('ORGANIZING', cases=total, completed=completed, passed=passed,
                  reused=reused, failed=len(failures), workers=workers, case=case)
    if failures:
        dump(out / 'organization_failures.json', failures)
        state('COLLECTION_QUALITY_FAILED', cases=total, passed=passed, reused=reused,
              failed=len(failures), rl_ready=False, cfd_replacement_accepted=False)
        return 1
    state('COLLECTED_PENDING_SCIENTIFIC_REVIEW', cases=total, passed=passed, reused=reused,
          rl_ready=False, cfd_replacement_accepted=False)
    return 0


def process_identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(start_ticks=fields[19],state=fields[0])
    except FileNotFoundError:
        return None


def same_live_process(pid, start_ticks):
    identity=process_identity(pid)
    return bool(identity and identity['start_ticks']==start_ticks and identity['state']!='Z')


def wait_handoff(path, out):
    """仅暂停旧队列调度进程；当前STAR继续，成功结束后由新队列接手。"""
    data=json.loads(path.read_text())
    parent=int(data['collector_pid']);child=int(data['solver_launcher_pid'])
    expected=str(Path(data['previous_out']).resolve()).encode()
    if not same_live_process(parent,data['collector_start_ticks']):
        raise ValueError('旧调度进程身份已变化，拒绝交接')
    cmdline=Path(f'/proc/{parent}/cmdline').read_bytes()
    if b'taskB-collect' not in cmdline or expected not in cmdline:
        raise ValueError('旧队列命令不匹配，拒绝发信号')
    os.kill(parent,signal.SIGSTOP)
    handoff_state=dict(stage='WAITING_CURRENT_CASE',current_case=data['current_case'],
        collector_paused=True,solver_interrupted=False)
    dump(out/'handoff_state.json',handoff_state)
    dump(out/'collection_state.json',handoff_state)
    print('WAITING_CURRENT_CASE: 仅暂停旧队列调度，当前求解继续',flush=True)
    try:
        while same_live_process(child,data['solver_start_ticks']):
            time.sleep(15)
    except BaseException:
        # 若用户终止交接服务，同步停止旧调度，禁止它自行恢复继续旧计划。
        if same_live_process(parent,data['collector_start_ticks']):
            os.kill(parent,signal.SIGTERM);os.kill(parent,signal.SIGCONT)
        raise
    if same_live_process(parent,data['collector_start_ticks']):
        os.kill(parent,signal.SIGTERM)
        os.kill(parent,signal.SIGCONT)
        deadline=time.monotonic()+120
        while same_live_process(parent,data['collector_start_ticks']):
            if time.monotonic()>deadline:
                raise RuntimeError('旧调度未退出，停止交接')
            time.sleep(.5)
    if not complete(Path(data['current_case'])):
        raise RuntimeError('当前求解未完整成功，停止交接，不自动重算')
    dump(out/'handoff_state.json',dict(stage='HANDOFF_COMPLETE',previous_case=data['current_case']))


def retryable_failure(case):
    """匹配已经观察到的 STAR 应用侧失败特征。"""
    try:
        evidence=json.loads((case/'raw_star/gpu_execution.json').read_text())
        if evidence.get('failure_code') != 'STAR_NONZERO_EXIT':
            return False
        return_code = evidence.get('star_return_code')
        if return_code not in (1, 32):
            return False
        log = (case / 'raw_star/starccm_flow_control.log').read_text(errors='replace')
        if return_code == 32:
            return 'resulted in error 702: cudaErrorLaunchTimeout,' in log and 'communicator AmgX_default_comm' in log
        if 'AMGX ERROR: Thrust failure' in log:
            return True
        abort = re.search(
            r'^MPI_ABORT was invoked on rank \d+ in communicator AmgX_default_comm\n'
            r'[ \t]+Proc: [^\n]+\n[ \t]+Errorcode: 1$',
            log, flags=re.MULTILINE,
        )
        if abort is None:
            return False
        # MPI 先中止，STAR 客户端随后失去服务端连接或对象属性。
        after_abort = log[abort.end():]
        return (
            'error: java.net.SocketException: Broken pipe' in after_abort
            or 'java.lang.NullPointerException: Cannot invoke "star.base.neo.NeoProperty.getDouble(String)" '
            'because the return value of "star.base.neo.ClientServerObject.getProperties()" is null' in after_abort
        )
    except (OSError,ValueError):
        return False


def recovery_allowed(case, retries, total_retries, no_progress, args):
    return (args.auto_recover and retries < args.max_retries
        and total_retries < args.max_total_retries and no_progress < args.max_no_progress
        and retryable_failure(case))


def wait_previous_unit(unit, previous_out, out):
    """等待旧服务故障退出；人工停止和正常完成都不会自动接管。"""
    while True:
        r=subprocess.run(['systemctl','--user','show',unit,'-p','LoadState','-p','ActiveState','-p','Result'],
            capture_output=True,text=True,check=True,timeout=20)
        status=dict(line.split('=',1) for line in r.stdout.splitlines() if '=' in line)
        if status.get('LoadState')=='not-found':
            raise RuntimeError('被监视的服务不存在，拒绝猜测并启动')
        if status.get('ActiveState') not in ('active','activating','deactivating','reloading'):
            record=json.loads((previous_out/'collection_state.json').read_text())
            if ('用户停止' in record.get('error','') or status.get('ActiveState')!='failed'
                    or status.get('Result') not in ('exit-code','timeout')):
                raise RuntimeError('旧队列正常完成或被人工停止；不自动恢复')
            if record.get('stage')!='STOPPED':
                raise RuntimeError('旧队列缺少明确失败记录；停止自动接管')
            attempts=list((previous_out/'cases').glob('*/raw_star/gpu_execution.json'))
            if not attempts or not retryable_failure(max(attempts,key=lambda p:p.stat().st_mtime).parent.parent):
                raise RuntimeError('旧队列故障未匹配可恢复的应用日志特征，停止接管')
            return
        dump(out/'collection_state.json',dict(stage='WAITING_PREVIOUS_FAILURE',unit=unit))
        time.sleep(15)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--power-limit',type=float,default=250)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--organize-only', action='store_true', help='只整理和质检现有原始数据，不启动 STAR')
    parser.add_argument('--organize-workers', type=int, default=4, help='并行处理工况数（默认4）')
    parser.add_argument('--handoff',type=Path,help='等待当前求解完成后安全接管旧调度')
    parser.add_argument('--auto-recover',action='store_true',help='对已核实日志特征的 STAR/AMGX 失败自动断点恢复')
    parser.add_argument('--max-retries',type=int,default=5)
    parser.add_argument('--max-total-retries',type=int,default=20)
    parser.add_argument('--max-no-progress',type=int,default=2)
    parser.add_argument('--retry-delay',type=float,default=600)
    parser.add_argument('--after-unit',help='等待既有服务故障退出后接管，不中断当前求解')
    parser.add_argument('--previous-out',type=Path)
    a=parser.parse_args(argv)
    if (a.max_retries<0 or a.max_total_retries<0 or a.max_no_progress<1
            or not math.isfinite(a.retry_delay) or a.retry_delay<0):
        parser.error('恢复次数与等待时间无效')
    if a.after_unit and (not a.execute or not a.previous_out or a.handoff):
        parser.error('--after-unit需--execute和--previous-out，不能与--handoff并用')
    if a.organize_workers < 1:
        parser.error('--organize-workers 必须大于0')
    batch=a.batch.resolve(); out=a.out.resolve()
    previous_out = a.previous_out.resolve() if a.organize_only and a.previous_out else None
    if previous_out is not None and (previous_out == out or not (previous_out / 'collected').is_dir()):
        parser.error('--organize-only 的 --previous-out 必须是其他已有整理产物的运行目录')
    out.mkdir(parents=True,exist_ok=True)
    if a.after_unit:
        def cancel_wait(sig, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,cancel_wait)
        signal.signal(signal.SIGINT,cancel_wait)
        try:
            wait_previous_unit(a.after_unit,a.previous_out.resolve(),out)
            dump(out/'collection_state.json',dict(stage='RETRY_COOLDOWN',seconds=a.retry_delay))
            time.sleep(a.retry_delay)
        except (Exception,KeyboardInterrupt) as exc:
            dump(out/'collection_state.json',dict(stage='STOPPED',error=str(exc) or '用户停止'))
            return 1
    if a.handoff:
        if not a.execute:
            parser.error('--handoff必须与--execute同时使用')
        def cancel_handoff(sig, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,cancel_handoff)
        signal.signal(signal.SIGINT,cancel_handoff)
        try:
            wait_handoff(a.handoff,out)
        except (Exception,KeyboardInterrupt) as exc:
            failure = dict(stage='STOPPED', error=str(exc) or '用户停止')
            dump(out/'handoff_state.json', failure)
            dump(out/'collection_state.json', failure)
            print('STOPPED', failure, flush=True)
            return 1
    lock=(batch/'.taskb_collect.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=json.loads(a.plan.read_text())['cases']
    originals=[Path(x['case']).resolve() for x in plan]
    def state(stage,**kw):
        target = out / 'collection_state.json'
        temporary = target.with_suffix('.json.tmp')
        dump(temporary, dict(stage=stage, updated_at=time.time(), **kw))
        temporary.replace(target)
        print(stage,kw,flush=True)
    if a.organize_only:
        try:
            return organize_batch(plan, originals, batch, out, previous_out, a.organize_workers, state)
        except (Exception, KeyboardInterrupt) as exc:
            state('STOPPED', error=str(exc) or '用户停止')
            return 1
    inventory=[]
    for original in originals:
        available=sources(original,batch,out)
        done=next((p for p in available if complete(p)),None)
        cp=latest_checkpoint(available)
        inventory.append(dict(case=str(original),complete_segment=str(done) if done else None,
                              checkpoint=str(cp[1]) if cp else None,restart_time=cp[0] if cp else None))
    dump(out/'inventory.json',inventory)
    if not a.execute:
        state('PREPARED',cases=len(originals));return 0
    child=None
    def stop(sig,frame):
        # 先退出 Popen.wait，释放其内部 waitpid 锁，再回收本队列的子进程。
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    total_retries=0
    try:
        for i,original in enumerate(originals):
            available=sources(original,batch,out)
            done=next((p for p in available if complete(p)),None)
            if done:
                state('SKIPPED_COMPLETE',case=original.name,index=i+1);continue
            retries=0;no_progress=0
            _, planned=schedule(original/'input/actuation_schedule.csv')
            initial_time=float(planned[0]['t_start'])
            first_cp=latest_checkpoint(available)
            previous_time=first_cp[0] if first_cp else initial_time
            while True:
                while True:
                    ok,reason=ready(a.power_limit)
                    if ok:break
                    state('WAITING_RESOURCES',reason=reason,case=original.name);time.sleep(30)
                storage_file=out/'storage.json'
                storage=json.loads(storage_file.read_text()) if storage_file.exists() else None
                if storage and not os.path.ismount(storage['mount']):
                    raise RuntimeError('数据盘未挂载，停止以避免写入系统盘')
                storage_path=Path(storage['data_dir']) if storage else out
                if __import__('shutil').disk_usage(storage_path).free < 45_000_000_000:
                    raise RuntimeError('可用磁盘不足45GB，停止以保留结果')
                suffix='' if retries==0 else f'_retry{retries:03d}'
                dest=out/'cases'/(original.name+suffix)
                if dest.exists():
                    raise RuntimeError('本轮已有尝试，重试必须使用新队列目录')
                cmd=prepare_segment(original,available,dest)
                state('RUNNING',case=original.name,segment=str(dest),index=i+1,total=len(originals))
                with (dest/'run_console.log').open('x') as log:
                    child=subprocess.Popen(cmd,cwd=dest,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    (dest/'launcher.pid').write_text(str(child.pid)+'\n')
                    code=child.wait()
                child=None
                if complete(dest):
                    state('RAW_SEGMENT_COMPLETE',case=original.name)
                    break
                after_cp=latest_checkpoint(sources(original,batch,out))
                after_time=after_cp[0] if after_cp else initial_time
                no_progress=no_progress+1 if after_time<=previous_time+1e-8 else 0
                dump(dest/'recovery_decision.json',dict(return_code=code,
                    retryable_application_failure=retryable_failure(dest),no_progress_failures=no_progress,
                    latest_checkpoint=str(after_cp[1]) if after_cp else None,
                    xid_confirmed=False))
                if not recovery_allowed(dest,retries,total_retries,no_progress,a):
                    raise RuntimeError(f'{original.name} 未完成，退出码{code}；恢复条件不满足或达到上限，保留现场停止')
                retries+=1;total_retries+=1;previous_time=after_time
                dump(out/'recovery_counters.json',dict(total_retries=total_retries))
                state('RETRY_COOLDOWN',case=original.name,retry=retries,
                    total_retries=total_retries,seconds=a.retry_delay,checkpoint=after_time)
                time.sleep(a.retry_delay)
                available=sources(original,batch,out)
        return organize_batch(plan, originals, batch, out, None, a.organize_workers, state)
    except KeyboardInterrupt:
        if child is not None and child.poll() is None:
            for sig, timeout in ((signal.SIGINT, 60), (signal.SIGTERM, 30)):
                try:
                    os.killpg(child.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    child.wait(timeout=timeout)
                    break
                except subprocess.TimeoutExpired:
                    continue
        state('STOPPED',error='用户停止')
        return 1
    except Exception as exc:
        state('STOPPED',error=str(exc))
        return 1
