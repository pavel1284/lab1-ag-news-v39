"""Independent monitoring service: JSON snapshot, append-only log and PNG chart."""
import argparse
import io
import json
import time
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import Response
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lab23.common import stamp
from lab6.service import load_config


def create_monitor(cfg):
    app = FastAPI(title='AG News monitor')
    path = cfg.runtime/'monitor.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)

    @app.get('/health')
    def health():
        return {'status': 'ok'}

    @app.get('/snapshot')
    def snapshot():
        try:
            r = httpx.get(f'http://{cfg.host}:{cfg.port}/metrics', timeout=2)
            r.raise_for_status()
            row = {'time': stamp(), 'healthy': True, **r.json()}
        except httpx.HTTPError:
            row = {'time': stamp(), 'healthy': False}
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False)+'\n')
        return row

    @app.get('/chart.png')
    def chart():
        rows = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot([int(r.get('requests', 0)) for r in rows], label='requests')
        ax.plot([int(r.get('rejected', 0)) for r in rows], label='rejected texts')
        ax.set_xlabel('Snapshot')
        ax.legend()
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        plt.close(fig)
        return Response(buf.getvalue(), media_type='image/png')

    return app


def main():
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/lab6.yaml')
    args = p.parse_args()
    cfg = load_config(args.config)
    uvicorn.run(create_monitor(cfg), host=cfg.host, port=cfg.monitor_port, log_level='warning')


if __name__ == '__main__':
    main()
