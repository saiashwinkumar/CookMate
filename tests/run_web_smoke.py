"""Start isolated test servers, run Playwright, and always clean up."""
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

root = Path(__file__).resolve().parents[1]
node = os.environ.get('NODE_BIN', 'node')
with tempfile.TemporaryDirectory(prefix='cookmate-web-') as directory:
    env = dict(os.environ, COOKMATE_PROXY_SECRET=secrets.token_urlsafe(32),
               COOKMATE_TEST_DB=str(Path(directory) / 'sessions.sqlite'),
               COOKMATE_API_URL='http://127.0.0.1:8088', NEXT_TELEMETRY_DISABLED='1',
               COOKMATE_TEST_DIST_DIR=os.environ.get('COOKMATE_TEST_DIST_DIR', '.next-smoke/experience'))
    if Path(node).is_absolute():
        env['PATH'] = str(Path(node).parent) + os.pathsep + env.get('PATH', '')
    processes = []
    try:
        for command, cwd in [([sys.executable, '-m', 'tests.web_india_server' if os.environ.get('COOKMATE_INDIA_SMOKE') == '1' else 'tests.web_guided_server' if os.environ.get('COOKMATE_GUIDED_SMOKE') == '1' else 'tests.web_server'], root),
                             ([node, 'node_modules/next/dist/bin/next', 'dev', '--hostname', '127.0.0.1', '--port', '3088'], root / 'code')]:
            processes.append(subprocess.Popen(command, cwd=cwd, env=env))
        for attempt in range(90):
            if any(process.poll() is not None for process in processes):
                raise RuntimeError('A test server exited before readiness.')
            try:
                with urlopen('http://127.0.0.1:3088/api/cookmate/health', timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError('Test servers did not become ready.')
        subprocess.run([node, str(root / ('tests/web_india.cjs' if os.environ.get('COOKMATE_INDIA_SMOKE') == '1' else 'tests/web_guided.cjs' if os.environ.get('COOKMATE_GUIDED_SMOKE') == '1' else 'tests/web_smoke.cjs'))], cwd=root, env=env, check=True)
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
