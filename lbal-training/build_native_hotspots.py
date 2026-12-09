"""Compile unchanged Python hotspot sources with Cython and a local Zig toolchain."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

HERE=Path(__file__).resolve().parent
SOURCES=[HERE.parent/'lbal-env/pure_encoding.py',HERE/'candidate_economics.py',HERE/'candidate_relations.py',HERE/'encoding_numeric.pyx']


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tools',type=Path,required=True)
    parser.add_argument('--build-dir',type=Path,required=True);args=parser.parse_args()
    tool_dir=args.tools.resolve();build=args.build_dir.resolve();build.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(tool_dir))
    import Cython
    import numpy as np
    from Cython.Compiler.Main import compile,CompilationOptions,default_options
    zig=tool_dir/'ziglang'/('zig.exe' if os.name=='nt' else 'zig')
    env=dict(os.environ,ZIG_GLOBAL_CACHE_DIR=str(build/'zig-global'),ZIG_LOCAL_CACHE_DIR=str(build/'zig-local'))
    manifest=dict(python=sys.version,cython=Cython.__version__,modules={})
    for source in SOURCES:
        name='_native_'+source.stem;cfile=build/(name+'.c')
        options=CompilationOptions(default_options,output_file=str(cfile),language_level=3,
                                   compiler_directives={'infer_types':source.suffix=='.pyx','binding':True})
        result=compile(str(source),options=options,full_module_name=name)
        if result.num_errors:raise RuntimeError('Cython compilation failed: '+str(source))
        output=source.parent/(name+sysconfig.get_config_var('EXT_SUFFIX'))
        cmd=[str(zig),'cc','-shared','-O3','-I'+sysconfig.get_path('include'),'-I'+np.get_include(),str(cfile)]
        if os.name=='nt':
            if sys.maxsize<=2**32:raise RuntimeError('Windows native build requires a 64-bit Python')
            # CPython 3.11 Windows headers define MS_WIN64 only in the MSVC
            # branch. Zig's GNU target needs the matching ABI flag explicitly.
            cmd+=['-target','x86_64-windows-gnu','-DMS_WIN64',str(Path(sys.base_prefix)/'libs'/f'python{sys.version_info.major}{sys.version_info.minor}.lib')]
        else:cmd+=['-fPIC']
        cmd+=['-o',str(output)]
        subprocess.run(cmd,env=env,check=True)
        manifest['modules'][source.stem]=dict(module=name,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),binary=output.name,binary_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
        print('Built',output.name,flush=True)
    (HERE/'native-hotspots-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')


if __name__=='__main__':main()
