# Acceptance rules of the benchmark: a run row is valid only if validate() returns no reasons.
import math

SCHEMA = 2
# a call starts only when the frequency cap of the bench core is at least this share of its hardware maximum
# (the same constant as BENCH_COOL_MIN_CAP in runners/telemetry.hpp)
COOL_MIN_CAP = 0.95
# bench.py prints the runner's exit code after the runner in the same shell; without this line the connection to the
# phone failed before the runner finished (or the host timed out), whatever adb itself returned
EXIT_MARKER = 'BENCH_EXIT '
PROCESS_REASONS = ('process_failed_or_incomplete', 'run_indices')
LEAKS = ('<think>', '</think>', '<|im_end|>', '<|im_start|>', '<start_of_turn>', '<end_of_turn>', '<|endoftext|>', '</s>')
OPTIONAL_TIMES = ('visible_ttft_ms', 'tokenize_ms', 'prefill_ms', 'decode_ms', 'decode_tps', 'library_total_ms')


def choose_core(cpus):
    """the CPU with the largest capacity (or, without capacities, the highest frequency), the lowest id on ties"""
    online = [c for c in cpus if c.get('online', True)]
    if all(c.get('capacity', 0) > 0 for c in online):
        key = 'capacity'
    else:
        key = 'max_freq_khz'
    return min(online, key=lambda c: (-c.get(key, 0), c['id']))['id']


def finite(v, positive):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and (v > 0 if positive else v >= 0)


def validate(row, case_id, mode, threads=1):
    """reasons why a run row is not a valid measurement (empty: valid)"""
    reasons = set()
    if row.get('schema') != SCHEMA:
        reasons.add('schema')
    if row.get('threads') != [threads, threads] or row.get('poll') != 0:
        reasons.add('threads_or_poll')
    if row.get('selected_cpu', -1) >= 0:
        # one CPU, or a cluster of identical CPUs (selected_cpu..selected_cpu_last) within which the thread may move
        first = row['selected_cpu']
        last = row.get('selected_cpu_last', first)
        inside = all(isinstance(row.get(k), int) and first <= row[k] <= last for k in ('cpu_start', 'cpu_end'))
        if not row.get('affinity_verified') or not inside:
            reasons.add('affinity')
    if row.get('case_id') != case_id:
        reasons.add('case_identity')
    if row.get('status') != 'ok':
        reasons.add(row.get('status') or 'missing_status')
    if row.get('deterministic') is False:
        reasons.add('non_deterministic')
    for k in ('wall_ms', 'ttft_ms'):
        if not finite(row.get(k), True):
            reasons.add(k)
    for k in OPTIONAL_TIMES:
        if row.get(k) is not None and not finite(row[k], False):
            reasons.add('invalid_' + k)
    if (row.get('decode_steps') or 0) > 0 and not (finite(row.get('decode_ms'), True) and finite(row.get('decode_tps'), True)):
        reasons.add('invalid_decode')
    if finite(row.get('ttft_ms'), True) and finite(row.get('wall_ms'), True) and row['ttft_ms'] > row['wall_ms'] + 0.001:
        reasons.add('timing_order')
    try:
        text = bytes.fromhex(row.get('text_hex', '')).decode('utf-8')
    except ValueError:
        reasons.add('utf8')
        text = ''
    if not text.strip() or '\ufffd' in text:
        reasons.add('invalid_output')
    if any(ord(ch) < 32 and ch not in '\t\r\n' for ch in text):
        reasons.add('control_bytes')
    if any(t in text for t in LEAKS):
        reasons.add('control_token_leak')
    if mode == 'speed':
        if (row.get('memory_samples') or 0) > 0:
            reasons.add('sampling_in_speed')
        if not finite(row.get('cool_wait_ms'), False) or not isinstance(row.get('cool_capped'), bool):
            reasons.add('missing_cool_gate')
    if mode == 'memory':
        if (row.get('memory_samples') or 0) < 2 or row.get('memory_read_errors'):
            reasons.add('memory_sampling')
        for k in ('rss_peak_kb', 'pss_peak_kb'):
            if not finite((row.get('memory') or {}).get(k), True):
                reasons.add('missing_memory_' + k)
    return sorted(reasons)


def retryable(transport_error, reasons):
    """a failed process may be repeated only when the connection to the phone failed and the calls it returned are valid;
    every other failure is final and reported"""
    return bool(transport_error) and bool(reasons) and set(reasons) <= set(PROCESS_REASONS)
