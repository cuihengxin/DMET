# Ce³⁺ AIMP / GPU

在 sk1login 的 Ln_GPU 目录提交 `sbatch run.sh`（单卡）或 `sbatch four.sh`（四卡）。直接调用用 `python main-aimp-ae.py -i ./CeO8`。脚本默认使用 CeO8。使用自己的目录时，沿用 CeO8 的 input.yaml、团簇、环境、SCEI 轨道、点电荷文件及命名。不同作业使用独立输入目录，输出写入输入目录。

环境需要 gpu-dmet-py311 中的 PySCF 2.15.1、GPU4PySCF 1.9.2、CuPy，以及 basis_set_exchange、PyYAML 和 sympy。Slurm 脚本从当前目录加载 AIMP-main 和 embed_sim。

    from embed_sim import gpu
    mf = gpu.density_fit(mf)
    mf.kernel()
    mc = gpu.sacasscf_mixer(mf, ncas, nelec)
    mc.kernel(mo)
    corr = gpu.sacasscf_nevpt2(mc, method='SC')

传入已加点电荷的 ROHF。mo 为 AVAS 生成的初始轨道。默认使用所有可见卡分摊各自旋内的态，ngpu=1 可指定单卡。先在一个进程中完成 CASCI，每个线程在指定卡上处理独立态，返回顺序与 CPU 一致。每张卡需容纳单态 DF 积分及工作区。SCF 和 CAS 使用单卡，CPU 生成三中心因子、求解自旋约束 CI 并计算部分微扰项。默认示例采用 AMFI。Ce12_energies.txt 的四列为 CAS、SC 校正、总能量（Ha）及相对能量（cm⁻¹），Ce12_mag.txt 为自旋轨道耦合后的相对能量（cm⁻¹）。

提交 `sbatch verify.sh` 对照 LiH⁺ 四态的 CPU、单卡和双卡 DF-NEVPT2，逐态容差 1e-8 Ha。

提交 `sbatch compare_ce.sh` 从 ce_cas_reference.npz 中固定的 CeO8 轨道和势出发，独立对照两种 CAS，再用同一组收敛轨道对照 CPU、单卡和可见多卡的 12 态 SC 校正。此文件仅用于回归验证。生产脚本对各自的输入重新构建 AIMP。

## GPU DF-DMET（Ce 单杂质）

在 Ln_GPU 目录用 GPU 环境执行 `python 01input/main-aimp-iplo.py -i ./CeO8`。每个任务使用独立输入目录。入口按 Ce 4f/5d 检查 CAS(1,12)，默认沿用原浴轨道阈值。输入目录会生成 Ce_es_cderi.h5、Ce_dmet_chk.h5 和能级文件。环境中需要带 mcscf.casscf 的 gpu4pyscf。

沿用 DFSSDMET 的局域化、浴轨道选择和回投影。GPU 负责分块投影三中心因子、嵌入 JK、CAS 轨道优化和 SC-NEVPT2 的主要收缩。投影按辅助基行写入 HDF5，预留磁盘空间约为 8 × 辅助基数 × 嵌入维数 × (嵌入维数 + 1) / 2 字节。SISO 在回投影后使用全团簇 DF-SOC。比较能量时须使用相同浴空间，嵌入总能量需计入环境常数。

执行 `python verify_dmet.py` 对照 LiH⁺ 两个双重态的 CPU/GPU 投影因子、SCF、CAS 与逐根 SC 校正，并检查回投影正交性。
