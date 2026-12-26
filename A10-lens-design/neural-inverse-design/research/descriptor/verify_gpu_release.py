"""Read-only verification after unpacking either study ZIP. Standard library only.

Run without arguments to examine every available frozen development and
held-out pair, or with --raw raw/gpu to also read full worker logs, all
binary batches and per-call journals. This checks internal consistency.
It is not a fresh optical replay, code signature or hardware attestation.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import hashlib
import json
import struct

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
RAYS = 6396


def expect(test, message):
    if not test:
        raise ValueError(message)


def read(file):
    return json.loads(file.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest()


def same_platform(record, device):
    expect(all(record[k] == v for k,v in device.items()), 'device, package or precision mismatch')
    expect(record['backend'] == 'gpu' and record['device'] == 'cuda:0' and record['x64']
           and record['tf32_override'] == '0' and record['matmul'] == 'highest', 'precision policy')
    for name, group in record['counts'].items():
        expect(group['device'] == 'cuda:0' and group['dtype'] == 'float64'
               and group['packets'] > 0 and group['designs'] >= group['packets'], 'device receipts '+name)


def match_score(item, other):
    return all(item[k] == other[k] for k in ('F', 'q', 'ids'))


def verify_case(path, lock):
    p = read(path/'paired.json')
    spec = lock['choices'][str(p['budget'])]
    hard = spec['device']
    seed = p['seed']
    expect(p['settings'] == spec['settings'] and p['uuid'] == hard['uuid'] and
           p['source'] == lock['upstream'], 'frozen method')
    if p['development']:
        expect(seed == lock['development_seed'] and path.name == spec['development'] and
               sha(path/'paired.json') == spec['development_sha'], 'development evidence')
    else:
        expect(seed in lock['seeds'] or (p['budget'] == 5000000 and seed in lock['supplement_5M']),
               'unregistered seed or budget')
    a, b, c = (DATA/p['groups'][s] for s in ('author','prefix','branch'))
    src = dict(author_input=a/'records.json', author_bills=a/'receipt.json',
               common=b/'first.json', caps=b/'limits.json', joint_setup=c/'config.json',
               joint_cost=c/'original.json', joint_prescriptions=c/'candidates.json',
               joint_source_reads=c/'reads.json', joint_device=c/'cuda.json')
    expect({k:sha(v) for k,v in src.items()} == p['artifacts'], 'source hashes')
    config = read(src['joint_setup'])
    expect(digest(config['code']) == spec['settings']['hash'] and
           all(config[k] == spec['settings'][k] for k in ('method','version','cap')), 'search code')
    prefix = read(src['common'])
    orig = read(src['author_input'])['records']
    offers = [r['after'] for r in orig]
    other = [r['after'] for r in prefix['first']]
    expect(prefix['seed'] == seed and digest(prefix) == p['prefix_sha'] and
           len(other) == 25 and other == offers[:25], 'shared first generation')
    receipt = read(src['author_bills'])
    expect(receipt['config']['device'] == hard, 'launcher precision')
    full = receipt
    if 'cut' in receipt:
        parent = read(src['author_input'])['cut']['parent_hashes']
        choices = [f.parent for f in DATA.glob('GD02*/receipt.json') if sha(f) == parent['receipt.json']]
        expect(len(choices) == 1 and all(sha(choices[0]/k) == v for k,v in parent.items()), 'parent of cut')
        full = read(choices[0]/'receipt.json')
        for key in ('groups','bills'):
            expect(full[key][:len(receipt[key])] == receipt[key], 'unaltered generation prefix')
    same_platform(full['worker'], hard)
    branch = read(c/'gpu.json')
    same_platform(branch, hard)
    gpu = read(src['joint_device'])
    expect(gpu['device'] == hard['uuid'] and gpu['pid'] == branch['pid'] and gpu['counts']
           and all(r['cuda_id'] == 0 and r['dtype'] == 'float64' for r in gpu['counts'].values()),
           'CUDA trace backend')
    bills = receipt['bills']
    expect(len(bills) == len(orig)+1 and len(orig)*100000 == p['budget'], 'author bills')
    for i, (row, bill) in enumerate(zip(orig,bills[1:]),1):
        expect(i == row['index'] == bill['index'] and bill['n'] == row['evaluations_used'] == 100000
               and bill['grad'] == row['post_optimization_gradient_evaluations_used']
               and bill['in_hash'] == row['input_sha256'] and bill['out_hash'] == row['output_sha256'],
               'task '+str(i))
    for scope, entries in (('shared', bills[1:26]), ('suffix', bills[26:])):
        r = p['accounting'][scope]
        expect([r[k] for k in ('n','g','f')] == [sum(v[k] for v in entries)
               for k in ('n','grad','forward')], 'charged '+scope)
    applied = read(src['joint_cost'])
    spent = applied['spent']
    money = spent['spent']
    for k in ('calls','gradients','algebraic','rays','derivative_rays'):
        expect(money[k] == sum(x.get(k,0) for x in spent['by_stage'].values()), 'stage charge '+k)
    ordered = read(src['joint_prescriptions'])
    expect(len(ordered) == applied['count'] == len(applied['scores']), 'submissions')
    for tag,score,error in applied['scores']:
        stored = read(c/'author'/(tag+'.json'))
        nominee = ordered[tag]
        expect(stored['F'] == score and abs(score - nominee['F']) == error and
               all(nominee[k] == stored[k] for k in ('q','ids','free','f')), 'author replay')
        other.append(stored)
    scalar = sum(x['designs'] for x in branch['counts'].values())
    expect(scalar == len(ordered)*2 and gpu['rays']+scalar*RAYS == money['rays'] and
           gpu['derivative_rays'] == money['derivative_rays'], 'replays and ray charges')
    acct = p['accounting']
    right = acct['suffix']
    f, d = money['rays'], money['derivative_rays']
    cost = money['calls']+money['gradients']+money['algebraic']
    expect(cost+acct['shared']['n'] == p['actual']['alternative_n'], 'shared plus total')
    cpu, wall = acct['joint_cpu'], acct['joint_supervised_wall']
    build = acct['charged_build']
    tests = dict(calls=[cost, right['n']], value_and_jac_rays=[f+d,right['n']*RAYS],
                 gradients=[money['gradients'],right['g']], derivative_rays=[d,right['g']*RAYS],
                 tangent_bound=[39*d,right['g']*RAYS], combined_bound=[f+39*d,right['n']*RAYS],
                 wall=[wall,right['active_wall']], cpu=[cpu,right['cpu']],
                 wall_with_build=[wall+build['wall'],right['active_wall']],
                 cpu_with_build=[cpu+build['cpu'],right['cpu']])
    passes = all(0 <= x <= y for x,y in tests.values()) and applied['within_time']
    expect(tests == p['tests'] and passes == p['training_caps_pass'], 'hard limits')
    for label, folder, items in (('original',a,offers),('joint',c,other)):
        file = folder/'champion.json'
        audit = folder/'gpu_audit'/label/'verification.json'
        replay = audit.with_name('author.json')
        r = p[label]
        expect(sha(file) == r['winner_sha'] and sha(audit) == r['audit_sha'] and
               sha(replay) == r['replay_sha'], 'audit input')
        winner = read(file)[label]
        raw_score = read(replay)
        expect(match_score(winner,raw_score) and raw_score['delta'] == 0. and
               raw_score['terms'] == r['six'], 'same author scoring')
        expect(match_score(r,winner) and r['F'] == min(t['F'] for t in items)
               and any(match_score(t,winner) for t in items), 'minimum fixed author loss')
        g = read(audit)
        expect(all(x['dtype'] == 'float64' and x['cuda_id'] == 0 for x in g['receipts']),
               'verification precision')
        expect(abs(sum(r['six'].values())-r['F']) < 1.e-10*max(1.,r['F']), 'six terms')
        expect(all(r.get(k) == g.get(k) for k in
                   ('F','max_poly_um','real_max_poly_um','valid','real_valid','mtf50','mtf100')),
               'independent image metrics')
        if r.get('max_poly_um') is not None:
            expect(r['max_poly_um'] == max(g['grid41']['poly_um']) and
                   len(g['grid41']['angles']) == 41, 'field maximum')
    before, after = p['original'], p['joint']
    improved = bool(passes and after.get('valid') and after['F'] < before['F'] and before.get('max_poly_um')
                    and after['max_poly_um'] < before['max_poly_um'])
    expect(improved == p['paired_win'], 'joint endpoint')
    print(path.name,seed,p['budget'],'caps',passes,'paired',improved)
    return p, full



def batch_values(path, stamp, key):
    """Stream every vectorized result, checking both hashes and sizes."""
    expect(stamp['id'] == key and sha(path) == stamp['tape_hash'], 'cohort digest')
    seen = Counter()
    with path.open('rb') as f:
        expect(f.readline() == b'LDG-CUDA-v1\n' and f.readline() == key.encode()+b'\n', 'header')
        while True:
            word = f.read(4)
            if not word:
                break
            n, = struct.unpack('<I', word)
            expect(1 <= n <= 300, 'population split')
            body = f.read(32+8*n)
            expect(len(body) == 32+8*n and hashlib.sha256(word+body).digest() == f.read(32), 'batch hash')
            seen[str(n)] += 1
            yield n, hashlib.sha256(body[32:]).hexdigest()
    stats = stamp['progress']
    expect(not stats['reused'] and not stats['queued'] and seen == stats['shapes'] and
           sum(int(k)*v for k,v in seen.items()) == stats['new'] == stamp['actual']['search_vmap'],
           'batch counts')


def verify_payments(path, group, key, stream):
    j = path/('commit_%05d.json'%group)
    state = read(j)
    records = path/('paid_%05d.jsonl'%group)
    expect(state['proof'] == sha(records) and state['index'] == group and state['launch'] == key,
           'dispatch evidence')
    by_pid = Counter()
    packet = Counter()
    with records.open() as lines:
        for line in lines:
            pid, tag, count, x, y, output = json.loads(line)
            expect(len(bytes.fromhex(x)) == 32, 'input hash')
            if tag == 'search_vmap':
                expect(output is None and (count,y) == next(stream,None), 'vector outputs')
            else:
                values = output if isinstance(output, list) else [output]
                b = struct.pack('<%dd'%len(values), *values)
                expect(count == 1 and hashlib.sha256(b).hexdigest() == y, 'scalar or gradient payload')
            by_pid[(pid,tag)] += count
            packet[tag] += 1
    expect(next(stream,None) is None and sum(packet.values()) == state['packets'] and
           sorted([[pid,tag,m] for (pid,tag),m in by_pid.items()]) == sorted(state['issued_by']),
           'disjoint physical calls')
    return by_pid, packet, state


def verify_raw(path, receipt=None):
    launch = read(path/'launch.json')
    key = digest(launch)
    complete = read(path/'finished.json')
    worker = read(path/'gpu.json')
    expect(complete['complete'] and complete['id'] == key and launch['dispatch'] == 'cohort', 'finished')
    same_platform(worker, launch['device'])
    roots = list(path.glob('logs/*/*/*/subprocess_io'))
    expect(len(roots) == 1, 'one job directory')
    s = roots[0]
    marks = [read(f) for f in sorted(s.glob('group_*.done.json'))]
    bills = [read(f) for f in sorted(s.glob('job_*.receipt.json'))]
    if receipt is not None:
        expect(launch == receipt['config'] and receipt['worker'] == worker and
               marks == receipt['groups'] and bills == receipt['bills'], 'raw to published')
    indices = [0]
    counts = Counter()
    for i, entry in enumerate(bills):
        expect(entry['index'] == i and entry['id'] == key and
               all(sha(s/('job_%05d.%s.json'%(i,k))) == entry[k+'_hash'] for k in ('in','out')),
               'worker I/O '+str(i))
        counts.update(entry['gpu_counts'])
    counts['search_vmap'] += counts.pop('search_shared',0)
    expect(counts == Counter({k:v['designs'] for k,v in worker['counts'].items()}), 'device totals')
    groups = [(0, iter(()))]
    for row in marks:
        i = row['indices'][0]
        indices.extend(row['indices'])
        groups.append((i, batch_values(s/('group_%05d.bin'%i), row, key)))
    expect(indices == list(range(len(bills))), 'job sequence')
    if launch.get('journal'):
        journal = read(path/'journal.json')
        # Canonical parsed JSON identifies a worker launch. The per-process
        # journal additionally commits to the exact bytes of the launch file.
        original_bytes = sha(path/'launch.json')
        expect(journal['launch'] == original_bytes, 'byte-level launch')
        tally = Counter()
        packets = Counter()
        commits = {}
        for i, stream in groups:
            calls, pkt, state = verify_payments(path, i, original_bytes, stream)
            for (pid,k), v in calls.items():
                tally[k] += v
            packets.update(pkt)
            for name, value in state['files'].items():
                expect(Path(name).name == name and sha(s/name) == value, 'worker commit')
            file = path/('commit_%05d.json'%i)
            commits[file.name] = sha(file)
        expect(journal['commits'] == commits and journal['combined'] == tally == counts and
               packets == Counter({k:v['packets'] for k,v in worker['counts'].items()}), 'journal totals')
    else:
        rows = [val for _, stream in groups for val in stream]
        expect(len(rows) == worker['counts']['search_vmap']['packets'] and
               sum(n for n, _ in rows) == counts['search_vmap'], 'raw vector totals')
    print(path.name, 'checked',len(marks),'generations,',counts['search_vmap'],'batch values,',
          counts['search_scalar'],'scalar search values')


def verify_checkpoint(path):
    """Read only. This study stopped just after the first generation."""
    cfg = read(path/'launch.json')
    launch = sha(path/'launch.json')
    stop = read(path/'journal_stop.json')
    usage = read(path/'usage.json')
    expect(stop['launch'] == launch and stop['parent_hash'] == sha(path/'journal_begin.json')
           and usage['status'] == 75 and usage['pid'] == stop['pid']
           and stop['reason'] == 'supervisor' and not (path/'finished.json').exists(), 'checkpoint exit')
    worker = read(path/'gpu.json')
    same_platform(worker,cfg['device'])
    work, = list(path.glob('logs/*/*/*/subprocess_io'))
    total = Counter()
    packet = 0
    for group in (0,1):
        stream = iter(())
        if group:
            stream = batch_values(work/'group_00001.bin', read(work/'group_00001.done.json'),digest(cfg))
        vals,pkt,mark = verify_payments(path,group,launch,stream)
        expect(all(sha(work/k)==v for k,v in mark['files'].items()), 'completed jobs intact')
        for (pid,k),v in vals.items():
            expect(pid == stop['pid'], 'origin')
            total[k] += v
        packet += sum(pkt.values())
    expect(total['search_scalar']+total['search_vmap']==2500000, 'complete first generation')
    cur = stop['current']
    rolling = path/'values_00026.part'
    expect(cur['index']==26 and sha(rolling)==cur['sha'], 'partial generation hash')
    partial = 0
    # A cooperative exit flushes the recovery journal. Secondary live text
    # and candidate tapes can trail the last completed device call.
    logged = [json.loads(x) for x in (path/'paid_00026.jsonl').read_text().splitlines()]
    vectors = 0
    with rolling.open('rb') as tape, (work/'group_00026.bin').open('rb') as batch:
        expect(batch.readline()==b'LDG-CUDA-v1\n' and batch.readline().strip()==digest(cfg).encode(),
               'partial tape identity')
        ordinal = 0
        while True:
            word = tape.read(4)
            if not word:
                break
            size, = struct.unpack('<I',word)
            expect(0 < size <= 8192, 'journal size')
            body = tape.read(size)
            expect(len(body)==size and hashlib.sha256(body).digest()==tape.read(32), 'partial packet values')
            pid,n,rank = struct.unpack_from('<iii',body,32)
            expect(pid==stop['pid'] and rank==1 and n==300 and size==44+8*n,'partial packet')
            if ordinal < len(logged):
                expect(logged[ordinal]==[pid,'search_vmap',n,body[:32].hex(),
                       hashlib.sha256(body[44:]).hexdigest(),None], 'partial dispatch prefix')
            packet_size = batch.read(4)
            if packet_size:
                payload = batch.read(32+8*n)
                expect(int.from_bytes(packet_size,'little')==n and payload[32:]==body[44:]
                       and hashlib.sha256(packet_size+payload).digest()==batch.read(32),'partial vector prefix')
                vectors += 1
            ordinal += 1
            total['search_vmap'] += n
            partial += n
            packet += 1
        expect(not batch.read(1) and (len(logged),vectors,ordinal)==(250,272,273), 'all paused records')
    expect(total == stop['issued'] and packet == stop['physical_packets'] and partial==81900,'paused totals')
    print('20260416 paused, 2500000 +',partial,'search values,',total['gradient_free'],'gradients')


def audit_release(raw=None, cases=()):
    lock = read(DATA/'GLOCK.json')
    if not cases:
        cases = []
        for f in sorted(DATA.glob('GX*/paired.json')):
            p = read(f)
            spec = lock['choices'].get(str(p['budget']))
            if spec and p['settings'] == spec['settings']:
                cases.append(f.parent)
    expect(cases, 'no active cases')
    observed, receipts = set(), {}
    for folder in cases:
        p, full = verify_case(folder, lock)
        code = (p['seed'],p['budget'])
        expect(code not in observed, 'one pair per seed and budget')
        observed.add(code)
        key = digest(full['config'])
        expect(receipts.setdefault(key,full) == full, 'one full job per set of cuts')
    totals = DATA/'GCOST/totals.json'
    paused = DATA/'GSTOP/full416'
    if paused.is_dir():
        verify_checkpoint(paused)
    if raw is not None:
        if paused.is_dir():
            expect(all(sha(f) == sha(raw/'full416'/f.relative_to(paused))
                       for f in paused.rglob('*') if f.is_file()),'duplicate checkpoint identity')
        if totals.exists():
            cost = read(totals)
            expect(cost['complete'], 'unfinished global ledger')
            for r in cost['records']:
                base = raw/r['job']
                expect(sha(base/'telemetry.jsonl') == r['telemetry_sha256'] and
                       read(base/'usage.json')['status'] == r['code'], 'raw supervisor logs '+r['job'])
            print('verified supervisor receipts', len(cost['records']))
        jobs = {}
        for path in raw.glob('*/finished.json'):
            f = path.with_name('launch.json')
            if not f.is_file():
                continue
            key = digest(read(f))
            if key in receipts:
                expect(key not in jobs, 'ambiguous completed raw job')
                jobs[key] = path.parent
        expect(set(jobs) == set(receipts), 'missing raw source')
        for key, folder in jobs.items():
            verify_raw(folder, receipts[key])
    print('verified',len(observed),'frozen pairs from',len(receipts),'parent trajectories')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, help='raw/gpu directory in the full archive')
    parser.add_argument('cases', type=Path, nargs='*', help='optional explicit folders e.g. data/GX15')
    args = parser.parse_args()
    audit_release(args.raw, args.cases)

