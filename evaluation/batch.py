"""Process-isolated joint-rollout shards, with explicit ports and full coverage."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def completed_records(source, jobs):
    """Retain finished episodes only, keeping their original global indices."""
    records = {}
    carried = source / 'retained_results.json'
    if carried.exists():
        for key, record in json.loads(carried.read_text()).items():
            index = int(key)
            row = record['summary']
            if not 0 <= index < len(jobs) or row['job'] != jobs[index] or row['status'] != 'finished':
                raise ValueError(f'Invalid previously retained episode {key}')
            records[index] = record
    for file in sorted(source.glob('part_*/episode_*/summary.json')):
        try:
            row = json.loads(file.read_text())
        except json.JSONDecodeError:
            continue  # Interrupted partial writes are unfinished episodes.
        if row['status'] != 'finished':
            continue
        index = int(file.parent.name.removeprefix('episode_'))
        if not 0 <= index < len(jobs) or row['job'] != jobs[index]:
            raise ValueError(f'Resume episode does not match original task list: {file}')
        if index in records:
            raise ValueError(f'Duplicate completed episode index {index}')
        records[index] = dict(summary=row, source=str(file.resolve()))
    return records


def aggregate(jobs, rows, benchmark=None):
    groups = {}
    for split in sorted({j.get('split', 'test') for j in jobs}):
        expected = sum(j.get('split', 'test') == split for j in jobs)
        done = [s for s in rows if s['job'].get('split', 'test') == split]
        outcomes = [s.get('outcome') or {} for s in done]
        successes = sum(bool(s.get('success')) for s in outcomes)
        group = dict(expected=expected, completed=len(done),
                             errors=sum(s['status'] == 'error' for s in done),
                             successes=successes,
                             success_rate=successes / expected,
                             mean_task_score=sum(float(s.get('task_score') or 0) for s in outcomes) / expected)
        if benchmark == 'hotpotqa' or any('answer_em' in outcome or 'answer_f1' in outcome for outcome in outcomes):
            group.update(answer_em=sum(float(s.get('answer_em') or 0) for s in outcomes) / expected,
                         answer_f1=sum(float(s.get('answer_f1') or 0) for s in outcomes) / expected)
        groups[split] = group
    overall = dict(expected=len(jobs), completed=len(rows),
                   successes=sum(group['successes'] for group in groups.values()))
    for key in ('success_rate', 'mean_task_score', 'answer_em', 'answer_f1'):
        if any(key in group for group in groups.values()):
            overall[key] = sum(group.get(key, 0) * group['expected'] for group in groups.values()) / len(jobs)
    return dict(expected=len(jobs), completed=len(rows), splits=groups, overall=overall,
                all_episodes_recorded=len(rows) == len(jobs),
                model_calls=sum(s.get('model_calls', 0) for s in rows),
                errors=sum(s['status'] == 'error' for s in rows))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--episodes', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--agent-port', type=int, required=True)
    p.add_argument('--wm-port', type=int, required=True)
    p.add_argument('--workers', type=int, required=True)
    p.add_argument('--resume-from', type=Path, help='Stopped previous batch; reuse finished episodes without renumbering')
    a = p.parse_args()
    jobs = json.loads(a.episodes.read_text())
    from evaluation.episode import validate
    config = validate(json.loads(a.config.read_text()), jobs)
    if not 1 <= a.workers <= len(jobs):
        p.error('workers must be between 1 and the episode count')
    retained = completed_records(a.resume_from.resolve(), jobs) if a.resume_from else {}
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    skip_file = out / 'completed_indices.json'
    skip_file.write_text(json.dumps(sorted(retained)))
    (out / 'retained_results.json').write_text(json.dumps(retained, indent=2))
    commands, children, logs = [], [], []
    try:
        for i in range(a.workers):
            command = [sys.executable, '-u', '-m', 'evaluation.episode',
                       '--config', str(a.config.resolve()), '--episodes', str(a.episodes.resolve()),
                       '--output', str(out / f'part_{i:03d}'),
                       '--agent-port', str(a.agent_port), '--wm-port', str(a.wm_port),
                       '--part-count', str(a.workers), '--part-index', str(i),
                       '--continue-on-error', '--skip-indices', str(skip_file), '--execute']
            log = (out / f'part_{i:03d}.log').open('x')
            logs.append(log)
            children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
            commands.append(command)
        (out / 'commands.json').write_text(json.dumps(commands, indent=2))
        while True:
            rows = [record['summary'] for record in retained.values()]
            for file in sorted(out.glob('part_*/episode_*/summary.json')):
                try:
                    rows.append(json.loads(file.read_text()))
                except json.JSONDecodeError:
                    pass  # An episode is finishing its atomic-sized summary write.
            report = aggregate(jobs, rows, config['benchmark'])
            report['retained_completed'] = len(retained)
            report['worker_exit_codes'] = [c.poll() for c in children]
            report['running_workers'] = sum(c.poll() is None for c in children)
            report['status'] = 'running' if report['running_workers'] else (
                'finished' if report['all_episodes_recorded'] and not report['errors']
                and all(c.returncode == 0 for c in children) else 'incomplete_or_errors')
            tmp = out / 'progress.tmp'
            tmp.write_text(json.dumps(report, indent=2))
            tmp.replace(out / 'progress.json')
            if not report['running_workers']:
                (out / 'summary.json').write_text(json.dumps(rows, indent=2))
                print(json.dumps(report), flush=True)
                break
            time.sleep(5)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for log in logs:
            log.close()
    if report['status'] != 'finished':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
