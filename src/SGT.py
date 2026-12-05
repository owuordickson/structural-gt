# SPDX-License-Identifier: GNU GPL v3

"""
A launcher for executing the application as a Window app or a Terminal app.
"""

import sys
from multiprocessing import freeze_support

if __name__ == "__main__":
    freeze_support()
    # NetworkSynth launches its GUI and workers with "sys.executable -m ...".
    if sys.argv[1:3] in (
        ["-m", "networksynth.gui_app"],
        ["-m", "networksynth.gui_preview"],
        ["-m", "networksynth.gui_run"],
    ):
        from runpy import run_module

        module = sys.argv[2]
        del sys.argv[1:3]
        if sys.platform == "win32" and module == "networksynth.gui_run":
            from sgtlib.utils.windows_job import contain_current_process_tree

            contain_current_process_tree()
        run_module(module, run_name="__main__", alter_sys=True)
    else:
        from sgtlib.entrypoints import main_gui

        main_gui()
