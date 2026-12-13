import ast
import os
import re
import shutil
import subprocess
from pathlib import Path

import setuptools
import torch
import torch_npu
from setuptools import find_packages
from setuptools.command.build_py import build_py
from torch.utils.cpp_extension import BuildExtension, CppExtension

MEGA_MOE_SKIP_BUILD = int(os.getenv('MEGA_MOE_SKIP_BUILD', '0')) == 1
MEGA_MOE_USE_LOCAL_VERSION = int(os.getenv('MEGA_MOE_USE_LOCAL_VERSION', '1')) == 1

# Host compiler flags are overridable so that older toolchains can be supported without
# patching this file: GCC 11 on CANN 9.1 lacks a usable <format>, and for it the
# header-only fmt shipped with Torch is used through -DFMT_HEADER_ONLY at -O1.
# The defaults below reproduce the original 910C build exactly.
MEGA_MOE_HOST_OPT = os.getenv('MEGA_MOE_HOST_OPT', '-O3')
MEGA_MOE_FMT_HEADER_ONLY = int(os.getenv('MEGA_MOE_FMT_HEADER_ONLY', '0')) == 1

# Number of AI cores per die to compile for. 24 is the 910C topology; the 20-core 910B4-1
# overrides it. The host value is forwarded to the JIT compiler by csrc/jit/jit.hpp, so this
# is the single place the count is chosen.
MEGA_MOE_NUM_AIC = os.getenv('MEGA_MOE_NUM_AIC', '24')
if not MEGA_MOE_NUM_AIC.strip().isdigit() or not 0 < int(MEGA_MOE_NUM_AIC) <= 64:
    raise SystemExit(f'MEGA_MOE_NUM_AIC must be an integer in 1..64, got {MEGA_MOE_NUM_AIC!r}')
persistent_env_names = (
    'DG_JIT_CACHE_DIR',
    'DG_JIT_DEBUG',
    'DG_JIT_DUMP_ASM',
    'DG_JIT_KERNEL_DEBUG_INFO',
    'DG_JIT_LAUNCH_TIMEOUT',
    'DG_JIT_PRINT_COMPILER_COMMAND',
    'DG_JIT_PRINT_LOAD_TIME',
)

ASCEND_HOME = os.environ.get(
    'ASCEND_HOME_PATH', os.environ.get('ASCEND_TOOLKIT_HOME', '/usr/local/Ascend/ascend-toolkit/latest')
)
TORCH_NPU_DIR = os.path.dirname(torch_npu.__file__)

cxx_flags = [
    '-std=c++20',
    MEGA_MOE_HOST_OPT,
    '-g1',
    '-fPIC',
    '-Wno-psabi',
    '-Wno-deprecated-declarations',
    f'-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}',
    f'-DMEGA_MOE_NUM_AIC={int(MEGA_MOE_NUM_AIC)}',
]
if MEGA_MOE_FMT_HEADER_ONLY:
    # Both halves of the fmt switch travel together: the format header must be available
    # header-only, and the compat shim must route mega_moe::format through fmt::format.
    cxx_flags += ['-DFMT_HEADER_ONLY', '-DMEGA_MOE_USE_FMT_FORMAT=1']
extra_link_args = ['-Wl,-Bsymbolic-functions']

current_dir = os.path.dirname(os.path.realpath(__file__))
patched_deep_jit_dir = os.path.join(current_dir, 'build', 'deep-jit')
sources = ['csrc/python_api.cpp']
build_include_dirs = [
    f'{ASCEND_HOME}/include',
    f'{TORCH_NPU_DIR}/include',
    f'{TORCH_NPU_DIR}/include/third_party/acl/inc',
    os.path.join(current_dir, 'mega_moe/include'),
    os.path.join(patched_deep_jit_dir, 'include'),
]
build_libraries = ['ascendcl', 'torch_npu', 'opapi', 'dl']
build_library_dirs = [
    f'{ASCEND_HOME}/lib64',
    f'{TORCH_NPU_DIR}/lib',
]


def get_package_version() -> str:
    with open(Path(current_dir) / 'mega_moe' / '__init__.py', 'r') as f:
        version_match = re.search(r'^__version__\s*=\s*(.*)$', f.read(), re.MULTILINE)
    public_version = ast.literal_eval(version_match.group(1))

    revision = ''
    if MEGA_MOE_USE_LOCAL_VERSION:
        try:
            status = subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()
            if status:
                revision = '+local'
            else:
                revision = '+' + subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
        except (OSError, subprocess.SubprocessError):
            revision = '+local'
    return f'{public_version}{revision}'


def get_ext_modules():
    if MEGA_MOE_SKIP_BUILD:
        return []
    return [
        CppExtension(
            name='mega_moe._C',
            sources=sources,
            include_dirs=build_include_dirs,
            libraries=build_libraries,
            library_dirs=build_library_dirs,
            extra_compile_args=cxx_flags,
            extra_link_args=extra_link_args,
        )
    ]


def resolve_deep_jit_patches() -> list:
    """DeepJIT header patches to stage, in application order.

    patches/ holds one patch per toolkit family. Only one may be active at a time: the 910C
    patch teaches the device query about NPU_ARCH, while the 910B4-1 patch replaces the
    formatting and unwinding internals outright. Applying both would conflict.

    MEGA_MOE_DEEP_JIT_PATCH selects the family by tag: '910c' (default) stages
    patches/deep-jit-910c.patch, '910b' stages patches/910b/*.patch, and 'all' stages both.
    """
    patch_root = Path(current_dir) / 'patches'
    tag = os.getenv('MEGA_MOE_DEEP_JIT_PATCH', '910c').strip().lower()
    if tag == '910c':
        return sorted(patch_root.glob('deep-jit-*.patch'))
    if tag == '910b':
        return sorted((patch_root / '910b').glob('*.patch'))
    if tag == 'all':
        return sorted(patch_root.glob('deep-jit-*.patch')) + sorted((patch_root / '910b').glob('*.patch'))
    raise SystemExit(f"MEGA_MOE_DEEP_JIT_PATCH must be one of '910c', '910b', 'all', got {tag!r}")


def prepare_patched_deep_jit() -> None:
    src_inc = Path(current_dir) / 'third-party' / 'deep-jit' / 'include'
    if not (src_inc / 'deep_jit').is_dir():
        raise RuntimeError(
            'Submodule third-party/deep-jit is not initialized. Please run: git submodule update --init --recursive'
        )
    staged_root = Path(patched_deep_jit_dir)
    shutil.rmtree(staged_root, ignore_errors=True)
    shutil.copytree(src_inc, staged_root / 'include')

    for patch_file in resolve_deep_jit_patches():
        if shutil.which('patch'):
            subprocess.check_call(['patch', '-p1', '--forward', '-s', '-d', str(staged_root), '-i', str(patch_file)])
        else:
            subprocess.check_call(
                ['git', 'apply', '--unsafe-paths', '--directory', 'build/deep-jit', str(patch_file)],
                cwd=current_dir,
            )
        print(f'Applied patch: {patch_file.relative_to(current_dir)} -> build/deep-jit/')


# Keep the 910C device-query patch outside the upstream DeepJIT submodule.
class CustomBuildExt(BuildExtension):
    def run(self):
        prepare_patched_deep_jit()
        super().run()


class CustomBuildPy(build_py):
    def run(self):
        self.generate_default_envs()
        self.generate_pyi_file()
        self.prepare_csrc_files()
        build_py.run(self)

    def prepare_csrc_files(self):
        dst = os.path.join(self.build_lib, 'mega_moe', 'csrc')
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(os.path.join(current_dir, 'csrc'), dst)

    def generate_pyi_file(self):
        # Imported here: the stub generator pulls in tree-sitter, which is only needed for
        # build_py. Keeping the import out of module scope lets `build_ext --inplace` work
        # on hosts without tree-sitter installed.
        from scripts.generate_pyi import generate_pyi_file
        generate_pyi_file(name='_C', root='./csrc/apis', output_dir='./stubs')
        pyi_source = os.path.join(current_dir, 'stubs', '_C.pyi')
        pyi_target = os.path.join(self.build_lib, 'mega_moe', '_C.pyi')
        if os.path.exists(pyi_source):
            os.makedirs(os.path.dirname(pyi_target), exist_ok=True)
            shutil.copy2(pyi_source, pyi_target)

    def generate_default_envs(self):
        defaults = {name: os.environ[name] for name in persistent_env_names if name in os.environ}
        code = f'# Pre-installed environment variables\npersistent_envs = {defaults!r}\n'
        envs_dir = os.path.join(self.build_lib, 'mega_moe')
        os.makedirs(envs_dir, exist_ok=True)
        with open(os.path.join(envs_dir, 'envs.py'), 'w') as f:
            f.write(code)


if __name__ == '__main__':
    setuptools.setup(
        name='mega_moe',
        version=get_package_version(),
        packages=find_packages('.', include=['mega_moe', 'mega_moe.*']),
        install_requires=[],
        package_data={'mega_moe': ['include/**/*']},
        ext_modules=get_ext_modules(),
        zip_safe=False,
        cmdclass={
            'build_py': CustomBuildPy,
            'build_ext': CustomBuildExt,
        },
    )
