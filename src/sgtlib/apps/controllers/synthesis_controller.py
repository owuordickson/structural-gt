# SPDX-License-Identifier: GNU GPL v3
"""
Pyside6 (GUI components) controller class for network synthesis.
"""

import os
import sys
from importlib.util import find_spec
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QStandardPaths, Slot

from ...utils.config_loader import load_synthesis_configs
from ...utils.sgt_utils import ProgressData, verify_path

ENTRY_MODULE = "networksynth.gui_app"

STDIN_FLAG = "--graph-from-stdin"
IMAGE_FLAG = "--image"
PACKAGE_DIR = os.path.join("src", "networksynth")

# -I keeps the working directory off sys.path, where the submodule folder would resolve
# as a namespace package (spec without origin), which the check rejects.
IMPORT_PROBE = [
    "-I",
    "-c",
    (
        "import importlib.util, sys; spec = importlib.util.find_spec('networksynth'); "
        "sys.exit(0 if spec is not None and spec.origin else 1)"
    ),
]

# Prints the requirements the interpreter lacks, read from the checkout's pyproject when
# given one, else from the installed package. Marked entries (extras, other platforms)
# are left alone.
REQUIREMENTS_PROBE = [
    "-I",
    "-c",
    (
        "import importlib.metadata as m, re, sys, tomllib\n"
        "if sys.argv[1]:\n"
        "    with open(sys.argv[1], 'rb') as f: specs = tomllib.load(f)['project']['dependencies']\n"
        "else:\n"
        "    specs = m.requires('networksynth') or []\n"
        "for spec in specs:\n"
        "    if ';' in spec: continue\n"
        "    try: m.distribution(re.match(r'[A-Za-z0-9][A-Za-z0-9._-]*', spec).group())\n"
        "    except m.PackageNotFoundError: print(spec)"
    ),
]

INSTALL_COMMAND = (
    'pip install "networksynth @ '
    'https://github.com/WilliamLuminary/NetworkSynth/archive/refs/heads/dist.zip"'
)

DEFAULT_REPO_DIR = Path(__file__).resolve().parents[4] / "networksynth"

VENV_PYTHON = (Path(".venv", "bin", "python"), Path(".venv", "Scripts", "python.exe"))

FETCH_COMMAND = "git submodule update --init --checkout networksynth"

# A frozen build's point inside its own bundle, which the child cannot use.
QT_ENV_VARS = (
    "QT_PLUGIN_PATH",
    "QT_QPA_PLATFORM_PLUGIN_PATH",
    "QML_IMPORT_PATH",
    "QML2_IMPORT_PATH",
)

STDERR_TAIL_LINES = 5


class SynthesisController(QObject):
    """
    Opens NetworkSynth, which generates synthetic networks modelled on an extracted graph.

    The Windows bundle starts NetworkSynth in another instance of StructuralGT.exe.
    Source installs use a Python interpreter and either an installed package or a checkout.
    The separate process isolates NetworkSynth's workers and thread settings.
    """

    def __init__(self, controller_obj, parent: QObject | None = None):
        super().__init__(parent)
        self._ctrl = controller_obj
        self._process: QProcess | None = None

        configs = load_synthesis_configs()
        self._bundled = (
            getattr(sys, "frozen", False)
            and not any(configs.values())
            and (spec := find_spec("networksynth")) is not None
            and spec.origin is not None
        )
        self._repo_dir = configs["repo_dir"]
        if not self._bundled and not self._repo_dir:
            self._repo_dir = self._submodule_dir()
        self._interpreter = configs["python_interpreter"] or self._resolve_interpreter()
        self._installed = self._bundled

    @staticmethod
    def _submodule_dir() -> str:
        """The NetworkSynth checkout, when there is one."""
        return str(DEFAULT_REPO_DIR) if DEFAULT_REPO_DIR.is_dir() else ""

    def _resolve_interpreter(self) -> str:
        """Find the bundled launcher, source interpreter, or checkout virtualenv."""
        if self._bundled or not getattr(sys, "frozen", False):
            return sys.executable
        if self._repo_dir == "":
            return ""
        for relative_path in VENV_PYTHON:
            candidate = Path(self._repo_dir) / relative_path
            if candidate.is_file():
                return str(candidate)
        return ""

    def _is_installed(self) -> bool:
        """Whether the interpreter can import NetworkSynth unaided.

        The chosen interpreter, not this one: a frozen build's differ.
        """
        if self._interpreter == "" or not verify_path(self._interpreter)[0]:
            return False
        probe = QProcess()
        probe.setStandardOutputFile(QProcess.nullDevice())
        probe.setStandardErrorFile(QProcess.nullDevice())
        probe.start(self._interpreter, IMPORT_PROBE)
        return probe.waitForFinished() and probe.exitCode() == 0

    def _missing_requirements(self) -> list[str]:
        """NetworkSynth's requirements the interpreter lacks, as pip specs. An installed
        package declares them itself; a checkout's are read from its pyproject."""
        pyproject = (
            "" if self._installed else os.path.join(self._repo_dir, "pyproject.toml")
        )
        if pyproject and not os.path.isfile(pyproject):
            return []
        probe = QProcess()
        probe.setStandardErrorFile(QProcess.nullDevice())
        probe.start(self._interpreter, REQUIREMENTS_PROBE + [pyproject])
        probe.waitForFinished()
        return bytes(probe.readAllStandardOutput()).decode().split("\n")[:-1]

    @property
    def package_dir(self) -> str:
        """The package inside the checkout, which is what we import."""
        return os.path.join(self._repo_dir, PACKAGE_DIR) if self._repo_dir else ""

    @Slot(result=str)
    def unavailable_reason(self) -> str:
        """Why synthesis cannot run at all, or an empty string. Cheap: no interpreter is asked."""
        if self._interpreter == "":
            return (
                "This build has no interpreter to run NetworkSynth with. Name one with "
                "'python_interpreter' under [synthesis-settings] in the config file, or "
                f"make a virtual environment in {os.path.join(self._repo_dir or str(DEFAULT_REPO_DIR), '.venv')}."
            )
        if not verify_path(self._interpreter)[0]:
            return f"No Python interpreter at {self._interpreter}."
        return ""

    def _launch_reason(self) -> str:
        """Why NetworkSynth cannot start now, or an empty string. Asks the interpreter each
        time, so a package installed since the last attempt is seen without a restart."""
        reason = self.unavailable_reason()
        if reason or self._bundled:
            return reason
        self._installed = self._is_installed()
        if not self._installed:
            if self._repo_dir == "":
                return (
                    f"{self._interpreter} cannot import networksynth, and there is no "
                    f"checkout in {DEFAULT_REPO_DIR}. Install it with '{INSTALL_COMMAND}', "
                    f"fetch the checkout with '{FETCH_COMMAND}', or name where it already "
                    "is with 'repo_dir' under [synthesis-settings] in the config file."
                )
            if not verify_path(self.package_dir)[0]:
                if self._repo_dir == str(DEFAULT_REPO_DIR):
                    return (
                        f"{DEFAULT_REPO_DIR} holds no {PACKAGE_DIR}. Fetch NetworkSynth "
                        f"with '{FETCH_COMMAND}', or install it with '{INSTALL_COMMAND}'."
                    )
                return f"No {PACKAGE_DIR} in {self._repo_dir}."
        missing = self._missing_requirements()
        if missing:
            specs = " ".join(f'"{spec}"' for spec in missing)
            return (
                "NetworkSynth needs packages this environment lacks. Install them with "
                f"'{self._interpreter} -m pip install {specs}'."
            )
        return ""

    @Slot(result=bool)
    def is_available(self) -> bool:
        """True when there is an interpreter to try with."""
        return self.unavailable_reason() == ""

    @Slot(result=str)
    def tooltip_text(self) -> str:
        reason = self.unavailable_reason()
        return (
            "Generate synthetic networks"
            if reason == ""
            else f"Synthesis unavailable: {reason}"
        )

    def _extracted_graph(self):
        """The graph currently in view, or None if nothing has been extracted yet."""
        sgt_obj = self._ctrl.get_selected_sgt_obj()
        if sgt_obj is None:
            return None, ""
        ntwk_p = sgt_obj.ntwk_p
        graph_obj = ntwk_p.graph_obj
        graph = graph_obj.nx_graph if graph_obj is not None else None
        return graph, (ntwk_p.img_path or "")

    @staticmethod
    def _as_graphml(graph) -> bytes:
        """Serialise to a buffer. Positions live in 'o', which GraphML cannot hold,
        so they are written out as plain x and y attributes."""
        import io

        import networkx as nx

        exported = nx.Graph()
        for node in graph.nodes():
            y, x = graph.nodes[node]["o"][-2:]
            exported.add_node(node, x=float(x), y=float(y))
        for source, target, data in graph.edges(data=True):
            weight = data.get("weight")
            if weight is None:
                exported.add_edge(source, target)
            else:
                exported.add_edge(source, target, weight=float(weight))

        buffer = io.BytesIO()
        nx.write_graphml(exported, buffer)
        return buffer.getvalue()

    @Slot()
    def open_synthesis_window(self):
        """Start NetworkSynth as a separate process and let it run on its own."""
        reason = self._launch_reason()
        if reason != "":
            self._ctrl.showAlertSignal.emit("Synthesis Unavailable", reason)
            return

        if (
            self._process is not None
            and self._process.state() != QProcess.ProcessState.NotRunning
        ):
            self._ctrl.showAlertSignal.emit(
                "Synthesis Running", "The synthesis window is already open."
            )
            return

        env = QProcessEnvironment.systemEnvironment()
        for var_name in QT_ENV_VARS:
            env.remove(var_name)
        if not self._installed:
            source_root = os.path.join(self._repo_dir, "src")
            existing = env.value("PYTHONPATH")
            env.insert(
                "PYTHONPATH",
                f"{source_root}{os.pathsep}{existing}" if existing else source_root,
            )

        graph, image = self._extracted_graph()
        arguments = ["-m", ENTRY_MODULE]
        if self._bundled:
            # Keep results outside PyInstaller's temporary extraction directory.
            documents = QStandardPaths.writableLocation(
                QStandardPaths.StandardLocation.DocumentsLocation
            )
            output = Path(documents) / "StructuralGT" / "NetworkSynth"
            arguments += ["--output-dir", str(output)]
        handover = b""
        if graph is not None and graph.number_of_nodes() > 0:
            handover = self._as_graphml(graph)
            arguments.append(STDIN_FLAG)
            if image:
                arguments += [IMAGE_FLAG, image]

        self._process = QProcess(self)
        self._process.setProgram(self._interpreter)
        self._process.setArguments(arguments)
        if self._repo_dir:
            self._process.setWorkingDirectory(self._repo_dir)
        self._process.setProcessEnvironment(env)
        self._process.finished.connect(self.handle_synthesis_finished)
        self._process.errorOccurred.connect(self.handle_synthesis_error)
        self._process.start()
        if handover:
            self._process.write(handover)
            self._process.closeWriteChannel()
        opened = "Opening the synthesis window with the extracted network..."
        self._report("info", opened if handover else "Opening the synthesis window...")

    def close_bundled_synthesis(self) -> None:
        """Stop synthesis before PyInstaller removes the shared bundle."""
        process = self._process
        if (
            not self._bundled
            or process is None
            or process.state() == QProcess.ProcessState.NotRunning
        ):
            return

        from psutil import NoSuchProcess, Process, wait_procs

        workers = []
        if process_id := process.processId():
            try:
                workers = Process(process_id).children(recursive=True)
            except NoSuchProcess:
                pass

        process.terminate()
        if not process.waitForFinished(2_000):
            process.kill()
            process.waitForFinished(1_000)
        for worker in reversed(workers):
            try:
                worker.terminate()
            except NoSuchProcess:
                pass
        wait_procs(workers, timeout=2)

    def handle_synthesis_finished(self, exit_code: int, exit_status) -> None:
        """Report how NetworkSynth ended, with its own last words when it ended badly."""
        crashed = exit_status == QProcess.ExitStatus.CrashExit
        if exit_code == 0 and not crashed:
            self._report("info", "Synthesis window closed.")
            return

        error_output = bytes(self._process.readAllStandardError()).decode(
            errors="replace"
        )
        tail = [line for line in error_output.splitlines() if line.strip()][
            -STDERR_TAIL_LINES:
        ]
        detail = "\n".join(tail) if tail else "no output"
        self._report("error", f"Synthesis exited with code {exit_code}:\n{detail}")

    def handle_synthesis_error(self, error) -> None:
        """A process that never started reports here instead of in 'finished'."""
        if error != QProcess.ProcessError.FailedToStart:
            return
        message = f"Could not start {self._interpreter}."
        self._report("error", message)
        self._ctrl.showAlertSignal.emit("Synthesis Error", message)

    def _report(self, msg_type: str, message: str) -> None:
        self._ctrl.handle_progress_update(
            ProgressData(type=msg_type, sender="GT", message=message)
        )
