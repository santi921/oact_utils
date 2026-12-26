from oact_utilities.utils import hpc


def test_write_flux_writes_job_in_root(tmp_path):
    d = tmp_path / "job1"
    d.mkdir()
    (d / "mol.inp").write_text("input")

    hpc.write_flux_no_template(str(d), two_step=False)
    assert (d / "flux_job.flux").exists()


def test_write_flux_no_template_sella_writes_in_root(tmp_path):
    d = tmp_path / "job2"
    d.mkdir()
    (d / "mol.inp").write_text("input")

    hpc.write_flux_no_template_sella_ase(str(d), two_step=False)
    assert (d / "flux_job.flux").exists()


def test_isolate_mpi_env_strips_multi_node_slurm():
    env = {
        "PATH": "/bin",
        "SLURM_JOB_NUM_NODES": "4",
        "SLURM_NNODES": "4",
        "SLURM_NODELIST": "n[1-4]",
        "SLURM_TASKS_PER_NODE": "128(x4)",
        "OMPI_MCA_ras": "^slurm",
    }
    before = dict(env)
    out = hpc.isolate_nested_mpi_env(env)
    assert not [k for k in out if k.startswith("SLURM_")]
    assert out["OMPI_MCA_plm"] == "isolated"
    assert out["OMPI_MCA_ras"] == "^slurm"
    assert out["PATH"] == "/bin"
    assert env == before


def test_isolate_mpi_env_strips_single_slot_slurm_step():
    out = hpc.isolate_nested_mpi_env({"SLURM_NNODES": "1", "SLURM_TASKS_PER_NODE": "1"})
    assert "SLURM_TASKS_PER_NODE" not in out
    assert out["OMPI_MCA_plm"] == "isolated"


def test_isolate_mpi_env_keeps_single_node_slurm_slots():
    """Single-node lanes rely on SLURM's task count for mpirun slots."""
    out = hpc.isolate_nested_mpi_env(
        {
            "SLURM_JOB_NUM_NODES": "1",
            "SLURM_NNODES": "1",
            "SLURM_NODELIST": "n1",
            "SLURMD_NODENAME": "n1",
            "SLURM_TASKS_PER_NODE": "128",
        }
    )
    assert out["SLURM_TASKS_PER_NODE"] == "128"
    assert out["SLURM_NODELIST"] == "n1"
    assert out["OMPI_MCA_orte_default_hostfile"] == "/dev/null"
    assert "OMPI_MCA_plm" not in out


def test_isolate_mpi_env_strips_pbs_and_mpi_session():
    out = hpc.isolate_nested_mpi_env(
        {
            "PBS_NODEFILE": "/var/spool/nodes",
            "PBS_JOBID": "1.pbs",
            "PMI_RANK": "0",
            "PMIX_SERVER_URI2": "x",
            "PMIX_MCA_gds": "hash",
            "OMPI_COMM_WORLD_RANK": "0",
            "OMPI_MCA_ess": "pmi",
            "OMPI_MCA_btl": "self,tcp",
        }
    )
    assert out.pop("PMIX_MCA_gds") == "hash"
    assert not [k for k in out if k.startswith(("PBS_", "PMI", "OMPI_COMM"))]
    assert "OMPI_MCA_ess" not in out
    assert out["OMPI_MCA_btl"] == "self,tcp"
    assert out["OMPI_MCA_plm"] == "isolated"
