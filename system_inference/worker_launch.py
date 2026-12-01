"""Expose daemon code to a separate Python worker without shadowing its dependencies."""
from pathlib import Path

CODE_ROOT = "/run/inferenced-code"
PACKAGE_ROOT = Path(__file__).resolve().parent


def code_mount():
    return ["--ro-bind", str(PACKAGE_ROOT), CODE_ROOT + "/system_inference"]


def module_command(python, module):
    script = (f"import runpy,sys; sys.path.insert(0,{CODE_ROOT!r}); "
              f"runpy.run_module({module!r},run_name='__main__',alter_sys=True)")
    return [python, "-I", "-c", script]
