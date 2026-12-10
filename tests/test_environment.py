"""Fresh training sessions should download models unless offline mode was requested."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which('bash'),'Bash runtime is needed for the training environment')
class TrainingEnvironmentTest(unittest.TestCase):
    def offline_setting(self, explicit=None):
        script=Path(__file__).resolve().parents[1]/'scripts/env.sh'
        with tempfile.TemporaryDirectory() as temp:
            env=os.environ.copy()
            env.pop('HF_HUB_OFFLINE',None)
            env.update(CONDA_DEFAULT_ENV='bricknet',RUNS=str(Path(temp)/'runs'),
                       LOGS=str(Path(temp)/'logs'),BRICKNET_DATA=str(Path(temp)/'data'))
            if explicit is not None:
                env['HF_HUB_OFFLINE']=explicit
            command=['bash','-c','source "$1"; printf "%s" "$HF_HUB_OFFLINE"','bash',str(script)]
            return subprocess.check_output(command,env=env,text=True).strip()

    def test_new_environment_allows_downloads(self):
        self.assertEqual(self.offline_setting(),'0')

    def test_explicit_offline_mode_is_preserved(self):
        self.assertEqual(self.offline_setting('1'),'1')


if __name__=='__main__':
    unittest.main()
