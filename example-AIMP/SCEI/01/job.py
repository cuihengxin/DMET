import os
import sys
import shutil
import subprocess
from pathlib import Path


# 进入当前轮次目录
os.chdir(Path(__file__).resolve().parent)
cycle = int(Path.cwd().name)
task = sys.argv[1] if len(sys.argv) > 1 else 'submit'


# python job.py 提交本轮计算
if task == 'submit':
    if cycle == 1:
        program = 'SCEI_w.py'
    else:
        program = 'SCEI_r_w.py'

    for folder in ['01Y', '02Al', '03O']:
        job = Path(folder, 'job_submit.sh').read_text()
        job = job.replace('SCEI_w.py', program)
        print('Submit', folder, program, flush=True)
        subprocess.run(['yhbatch'], cwd=folder, input=job, text=True, check=True)


# python job.py next 三个中心算完后准备下一轮
elif task == 'next':
    nextdir = Path('..') / f'{cycle + 1:02d}'
    if nextdir.exists():
        sys.exit(f'{nextdir} 已存在，请检查下一轮目录')

    # 先检查本轮轨道，再复制整个目录
    for folder, atom in [('01Y', 'Y'), ('02Al', 'Al'), ('03O', 'O')]:
        for name in ['MO_COEFF', 'MO_ENERGY']:
            file = Path(folder, f'{name}_{atom}.txt')
            if not file.is_file() or file.stat().st_size == 0:
                sys.exit(f'缺少轨道数据：{file}')

    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir='..') as tmp:
        workdir = Path(tmp) / nextdir.name
        shutil.copytree('.', workdir)

        def copy_mo(atom, source, target):
            shutil.copy(source + '/MO_COEFF_' + atom + '.txt', workdir / target)
            shutil.copy(source + '/MO_ENERGY_' + atom + '.txt', workdir / target)

        # Y 的轨道给 Al 和 O
        copy_mo('Y', '01Y', '02Al')
        copy_mo('Y', '01Y', '03O')

        # Al 的轨道给 Y 和 O
        copy_mo('Al', '02Al', '01Y')
        copy_mo('Al', '02Al', '03O')

        # O 的轨道给 Y 和 Al
        copy_mo('O', '03O', '01Y')
        copy_mo('O', '03O', '02Al')

        workdir.rename(nextdir)
    print('下一轮目录', nextdir)

else:
    sys.exit('Usage: python job.py [submit|next]')
