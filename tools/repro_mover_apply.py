#!/usr/bin/env python3
"""Check mover writing on disposable workspaces and a private daemon/socket.

Failure injection and exact equal-stamp refresh are covered by semantic::mover
unit tests. This probe checks real MCP serialization, next queries, parallel
applies and an unread apply response. It never replaces the installed binary.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from repro_mover_reliability import Client, mover_result, write


def fixture(root):
    write(root, 'Cargo.toml', '[package]\nname="fixture"\nversion="0.1.0"\nedition="2021"\n[workspace]\n')
    write(root, 'src/lib.rs', '''pub mod source;
pub mod destination;
pub mod other;
pub fn call() -> u32 { source::foo() + source::bar() }
#[test]
fn answer() { assert_eq!(call(), 15); }
''')
    write(root, 'src/source.rs', 'pub fn foo() -> u32 { 7 }\npub fn bar() -> u32 { 8 }\n')
    write(root, 'src/destination.rs', '')
    write(root, 'src/other.rs', '')


def sources(root):
    return {str(p.relative_to(root)): p.read_text() for p in root.rglob('*.rs')}


def refused(reply):
    return 'error' in reply or reply.get('result', {}).get('isError', False)


def move(client, root, name):
    return client.tool('move_item', root, item=f'fixture::source::{name}',
                       destination='fixture::destination', apply=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    report = {}
    with tempfile.TemporaryDirectory(prefix='apply-', dir=args.scratch.resolve()) as temporary:
        scratch = Path(temporary)
        sock = scratch / 'mcp.sock'
        env = dict(os.environ, RMC_BACKGROUND_SYNC='0', RMC_EP_CENSUS='0',
                   CARGO_TARGET_DIR=str(scratch / 'target'), TMPDIR=str(scratch))
        env.pop('RMC_DAEMON', None)
        clients = []
        daemon = None
        try:
            with (scratch / 'daemon.log').open('w') as log:
                daemon = subprocess.Popen([str(binary), '--daemon', '--socket', str(sock), '--idle-secs', '0'],
                                          cwd=scratch, env=env, stdout=log, stderr=log)
                deadline = time.monotonic() + 30
                while not sock.exists():
                    if daemon.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError('private daemon did not start')
                    time.sleep(0.05)
                def connect():
                    client = Client(sock)
                    clients.append(client)
                    return client
                client, other = connect(), connect()

                root = scratch / 'parallel'
                fixture(root)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(move, c, root, name) for c, name in [(client, 'foo'), (other, 'bar')]]
                    report['parallel'] = [f.result() for f in futures]
                assert all(mover_result(reply)['written'] for reply in report['parallel'])
                text = (root / 'src/destination.rs').read_text()
                assert text.count('fn foo') == text.count('fn bar') == 1, text
                report['next_definition'] = client.tool('find_definition', root, symbol_name='foo', exact=True)
                assert 'destination.rs' in json.dumps(report['next_definition'])
                before = sources(root)
                report['replay'] = move(client, root, 'foo')
                assert refused(report['replay']) and sources(root) == before

                stale = scratch / 'same_stamps'
                fixture(stale)
                client.tool('find_definition', stale, symbol_name='foo', exact=True)
                for path in [stale / 'src/source.rs', stale / 'src/lib.rs']:
                    stat = path.stat()
                    path.write_text(path.read_text().replace('foo', 'zip'))
                    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                    assert path.stat().st_size == stat.st_size and path.stat().st_mtime_ns == stat.st_mtime_ns
                before = sources(stale)
                report['stale_apply'] = move(client, stale, 'foo')
                assert refused(report['stale_apply']) and sources(stale) == before
                report['after_stale'] = client.tool('find_definition', stale, symbol_name='zip', exact=True)
                assert 'source.rs' in json.dumps(report['after_stale'])
                report['fresh_apply'] = move(client, stale, 'zip')
                assert mover_result(report['fresh_apply'])['written']

                lost = scratch / 'unread_response'
                fixture(lost)
                client.tool('find_definition', lost, symbol_name='foo', exact=True)
                unread = connect()
                unread.send({'jsonrpc': '2.0', 'id': 999, 'method': 'tools/call', 'params': {
                    'name': 'move_item', 'arguments': {'directory': str(lost),
                        'item': 'fixture::source::foo', 'destination': 'fixture::destination', 'apply': True}}})
                deadline = time.monotonic() + 30
                while ('fn foo' not in (lost / 'src/destination.rs').read_text()
                       or 'fn foo' in (lost / 'src/source.rs').read_text()
                       or 'destination::foo' not in (lost / 'src/lib.rs').read_text()):
                    if time.monotonic() >= deadline:
                        raise TimeoutError('apply did not publish before losing its response')
                    time.sleep(0.01)
                # The response is deliberately never read. The disk and a new
                # query, not a successful RPC, are the oracle of what happened.
                unread.close()
                clients.remove(unread)
                report['unread_next_definition'] = client.tool('find_definition', lost, symbol_name='foo', exact=True)
                assert 'destination.rs' in json.dumps(report['unread_next_definition'])
                before = sources(lost)
                report['unread_manual_replay'] = move(client, lost, 'foo')
                assert refused(report['unread_manual_replay']) and sources(lost) == before

                for root in [root, stale, lost]:
                    result = subprocess.run(['cargo', 'test', '-p', 'fixture', '--lib'], cwd=root, env=env,
                                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
                    report[root.name + '_compile'] = {'code': result.returncode, 'output': result.stdout}
                    assert result.returncode == 0, result.stdout
                    assert not list(root.rglob('.rmc-mover-*')), 'staging files leaked'
                print('parallel, equal stamps, unread response, next queries and compilation: ok', flush=True)
        finally:
            for client in clients:
                client.close()
            if daemon is not None:
                daemon.terminate()
                try:
                    daemon.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    daemon.kill()
                    daemon.wait()
            report['daemon_log'] = (scratch / 'daemon.log').read_text() if (scratch / 'daemon.log').exists() else ''
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
