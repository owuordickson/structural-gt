# -*- mode: python ; coding: utf-8 -*-
import os
from glob import glob
from PyInstaller.utils.hooks import (
    check_requirement,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

for requirement in ('networksynth==4.1.1', 'POT~=0.9.7', 'psutil~=7.2.2', 'wandb~=0.28.2'):
    if not check_requirement(requirement):
        raise SystemExit(
            f'The Windows build needs {requirement}. '
            'See the Windows standalone build instructions in README.md.'
        )

synthesis_data = collect_data_files('networksynth') + copy_metadata('networksynth')
# W&B launches its packaged executable for optional sweep tracking.
synthesis_data += collect_data_files('wandb') + copy_metadata('wandb')
synthesis_modules = collect_submodules('networksynth', on_error='raise')

# Collect ovito plugin DLLs
ovito_dlls = glob('.venv_sgt/Lib/site-packages/ovito/plugins/*.dll')

# Collect StructuralGT .pyd files
# sgt_pyds = glob('src/sgtlib/compute/c_lang/*.pyd')

a = Analysis(
    ['src/SGT.py'],
    pathex=[os.path.abspath("src")],  # Absolute path for reliability
    binaries=[(dll, 'ovito/plugins') for dll in ovito_dlls] + collect_dynamic_libs('wandb'),
    datas=[('src/sgtlib/apps/qml', 'sgtlib/apps/qml')] + synthesis_data,
    hiddenimports=collect_submodules('ovito') + synthesis_modules + [
    'PySide6.QtQml',
    'PySide6.QtQuick',
    'multiprocessing',
    'multiprocessing.popen_spawn_win32',  # for Windows
    'subprocess',
    'pip'],  # Add dependencies
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

"""splash = Splash(
    'splash.jpg',
    binaries=a.binaries,
    datas=a.datas,
    text_pos=(10, 50),
    text_size=12,
    text_color='black'
)"""

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    #splash,                   # <-- both, splash target
    #splash.binaries,          # <-- and splash binaries
    [],
    name='StructuralGT',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['icon.ico'],
)
