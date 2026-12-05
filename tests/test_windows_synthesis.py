import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import suppress
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[1] / "src" / "SGT.py"

# Stand in for a run with a dataset child and a worker under that child.
RUN_MODULE = """\
import subprocess
import sys
import time

depth = int(sys.argv[1])
if depth:
    subprocess.run(
        [sys.executable, "-B", "-m", "networksynth.gui_run", str(depth - 1)],
        stderr=subprocess.DEVNULL,
        check=True,
    )
else:
    time.sleep(30)
"""


@unittest.skipUnless(sys.platform == "win32", "Windows process cleanup")
class TestWindowsSynthesis(unittest.TestCase):
    def test_force_stopping_run_cleans_up_workers(self):
        try:
            import psutil
        except ImportError:
            self.skipTest("The NetworkSynth build environment provides psutil")

        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "networksynth"
            package.mkdir()
            (package / "__init__.py").touch()
            (package / "gui_run.py").write_text(RUN_MODULE, encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=directory)
            with subprocess.Popen(
                # Launch the interpreter directly to avoid a virtualenv redirector process.
                [
                    sys._base_executable,
                    "-B",
                    str(LAUNCHER),
                    "-m",
                    "networksynth.gui_run",
                    "2",
                ],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            ) as run:
                workers = []
                try:
                    deadline = time.monotonic() + 10
                    with suppress(psutil.NoSuchProcess):
                        root = psutil.Process(run.pid)
                        while run.poll() is None and time.monotonic() < deadline:
                            workers = root.children(recursive=True)
                            if len(workers) == 2:
                                break
                            time.sleep(0.05)
                    if run.poll() is not None:
                        self.fail(run.stderr.read().decode(errors="replace"))
                    self.assertEqual(
                        len(workers), 2, "The test run did not start both workers"
                    )

                    # NetworkSynth's Windows force-stop uses Popen.kill().
                    run.kill()
                    run.wait(timeout=5)
                    _, alive = psutil.wait_procs(workers, timeout=3)
                    self.assertFalse(alive, "Workers survived the force-stopped run")
                finally:
                    if run.poll() is None:
                        with suppress(psutil.NoSuchProcess):
                            workers = psutil.Process(run.pid).children(recursive=True)
                    run.kill()
                    for worker in reversed(workers):
                        with suppress(psutil.NoSuchProcess):
                            worker.kill()
                    psutil.wait_procs(workers, timeout=3)
