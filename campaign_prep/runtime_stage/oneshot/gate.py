"""Validation-first admission gate (campaign-local extension of the one-shot runtime).

The controller runs only the predeclared pilot jobs while phase == 'validation'. When they are terminal it calls the
adapter's gate function on saved pilot outputs, writes an immutable gate-result file plus an exposure event, and admits
broad search only on an overall 'pass' that matches the frozen protocol identity.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .common import atomic, digest, inside, load_adapter, read, sha


def _iso(t):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t))


def identities(root, c):
    root = Path(root); seal = read(root / 'seal.json')
    code = root / 'snapshots' / seal['snapshot'] / 'code'
    contract_rel = next(k for k in seal['evidence'] if Path(k).name.startswith('validation_contract'))
    ev_files = [code / c['adapter'], *(sorted((code / 'ds4').glob('common.py')))]
    return {
        'contract_path': contract_rel, 'contract_sha256': seal['evidence'][contract_rel],
        'runtime_sha256': digest(seal['runtime']), 'source_sha256': seal['snapshot'],
        'evaluator_sha256': digest({str(p.relative_to(code)): sha(p) for p in ev_files}),
        'data_manifest_sha256': digest(seal['inputs']),
        'split_manifest_sha256': sha(c['protocols']['screen']['split']),
    }


def run_gate(root, c, state, pilot_jobs):
    root = Path(root); ids = identities(root, c)
    contract = read(root / ids['contract_path'])
    attempt = len(state.get('gate_attempts', [])) + 1
    pilots = {}
    for j in pilot_jobs:
        pilots[j['pilot']] = {'status': j['status'], 'evaluation': None, 'directory': str(root / j['directory']) if j.get('directory') else None,
                              'params': j['params'], 'job_id': j['job_id'], 'seed': j['seed']}
        if j['status'] == 'complete':
            rec = read(root / 'records' / f"{j['job_id']}_attempt_{j['attempt']:03d}.json")
            pilots[j['pilot']]['evaluation'] = rec['evaluation']
    started = time.time(); concerns = []
    try:
        adapter = load_adapter(root)
        fn = getattr(adapter, c['validation_gate']['function'])
        checks = fn({'inputs': c['inputs'], 'split': c['protocols']['screen']['split'], 'pilots': pilots, 'contract': contract})
    except Exception as e:  # a crashing gate never admits search
        checks = []; concerns.append(f'gate function error: {type(e).__name__}: {e}')
    required = {r['id']: r for r in contract.get('required_checks', []) if r.get('required')}
    got = {ch['id']: ch for ch in checks}
    for rid in required:
        if rid not in got: concerns.append(f'required check missing: {rid}')
    for ch in checks:
        if ch['status'] not in ('pass', 'not_applicable'): concerns.append(f"{ch['id']}: {ch['status']}")
        for e in ch.get('evidence', []):
            e.setdefault('sha256', sha(e['path']) if Path(e['path']).is_file() else None)
    if any(ch['status'] == 'fail' for ch in checks): status = 'fail'
    elif concerns or not checks or not required: status = 'inconclusive'
    else: status = 'pass'
    ref = pilots.get(c['validation_gate'].get('reference_pilot', ''), {})
    unc = next((ch['observed'] for ch in checks if ch['category'] == 'uncertainty'), None)
    result = {
        'schema_version': 1, 'campaign_id': c['id'], 'attempt_id': attempt, 'protocol_id': contract.get('protocol_id'),
        **{k: v for k, v in ids.items() if k != 'contract_path'},
        'environment_manifest': {'path': 'environment.json', 'sha256': sha(root / 'environment.json')},
        'started_at_utc': _iso(started), 'finished_at_utc': _iso(time.time()), 'original_deadline_utc': _iso(state['deadline']),
        'status': status, 'checks': checks,
        'pilot_record_refs': [{'pilot': k, 'job_id': v['job_id'], 'status': v['status'], 'directory': v['directory']} for k, v in pilots.items()],
        'oof_coverage': (ref.get('evaluation') or {}).get('coverage'), 'fold_scores': (ref.get('evaluation') or {}).get('per_fold', []),
        'uncertainty': unc, 'unresolved_concerns': concerns,
        'termination_reason': None if status == 'pass' else f'validation_{status}',
        'broad_search_admitted': status == 'pass', 'audit_independence': 'unavailable',
    }
    path = root / 'gate' / f'gate_result_attempt_{attempt:03d}.json'
    if path.exists(): raise ValueError('gate result attempt already exists')
    atomic(path, result)
    with (root / 'exposure.jsonl').open('a') as f:
        f.write(json.dumps({'schema_version': 1, 'time_utc': _iso(time.time()), 'campaign_id': c['id'], 'protocol_id': contract.get('protocol_id'),
                            'role': 'development', 'consumer': 'program:gate', 'artifact': str(path.relative_to(root)),
                            'decision': f'admission={status}', 'note': 'pilot development OOF scores read by the gate'}) + '\n')
    entry = {'attempt': attempt, 'status': status, 'path': str(path.relative_to(root)), 'sha256': sha(path), **ids}
    state.setdefault('gate_attempts', []).append(entry)
    return entry


def verify_admission(root, c, state):
    """On resume: admission requires the recorded pass to match current frozen identities."""
    root = Path(root); last = (state.get('gate_attempts') or [None])[-1]
    if not last or last['status'] != 'pass': raise ValueError('search phase without a recorded gate pass')
    p = inside(root, last['path'])
    if sha(p) != last['sha256']: raise ValueError('gate result file changed')
    now = identities(root, c)
    for k, v in now.items():
        if last.get(k) != v: raise ValueError(f'gate identity changed: {k}')
