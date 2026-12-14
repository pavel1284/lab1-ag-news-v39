"""Manage real local HTTP services for experiments, always terminate owned processes."""
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

from lab5.evidence import write_json


class Server:
    def __init__(self, cfg, path, parallel=False):
        self.cfg, self.path, self.parallel = cfg, Path(path), parallel
        self.base = f'http://{cfg.host}:{cfg.port}'
        self.proc = None

    def start(self):
        try:
            r = httpx.get(self.base+'/health', timeout=.5)
            if r.status_code == 200:
                raise RuntimeError(f'Port already occupied: {self.base}')
        except httpx.RequestError:
            pass
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_json(self.path, self.cfg.model_dump(mode='json'))
        cmd = [sys.executable, '-m', 'lab6.service', '--config', str(self.path)]
        if self.parallel:
            cmd.append('--parallel')
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        self.proc = subprocess.Popen(cmd, env=env)
        try:
            end = time.monotonic()+120
            while time.monotonic() < end:
                if self.proc.poll() is not None:
                    raise RuntimeError(f'Service exited: {self.proc.returncode}')
                try:
                    if httpx.get(self.base+'/health', timeout=1).status_code == 200:
                        return self
                except httpx.RequestError:
                    pass
                time.sleep(.25)
            raise RuntimeError('Service health timeout')
        except BaseException:
            self.stop()
            raise

    def stop(self, kill=False):
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                children = psutil.Process(self.proc.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                children = []
            if kill:
                self.proc.kill()
            else:
                self.proc.terminate()
            for child in children:
                try:
                    child.kill()
                except psutil.Error:
                    pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


def request(client, method, url, **kwargs):
    start = time.perf_counter()
    try:
        r = client.request(method, url, **kwargs)
        try:
            body = r.json()
        except ValueError:
            body = r.text
        return {'code': r.status_code, 'ms': (time.perf_counter()-start)*1000, 'body': body}
    except httpx.RequestError as exc:
        return {'code': 0, 'ms': (time.perf_counter()-start)*1000, 'body': str(exc)}


def summary(results):
    import numpy as np
    n = len(results)
    times = [r['ms'] for r in results]
    return {'sent': n, 'ok': sum(r['code'] == 200 for r in results), 'lost': sum(r['code'] == 0 for r in results),
            'success_rate': sum(r['code'] == 200 for r in results)/max(n, 1),
            **{f'p{q}_ms': float(np.percentile(times, q)) if times else 0. for q in (50, 95, 99)}}
