import os
import subprocess
import unittest
from unittest.mock import Mock, patch

from app.whisper_setup import run_whisper_installer


class WhisperInstallerTests(unittest.TestCase):
    def setUp(self):
        self.ctx = Mock()
        self.popen_patcher = patch('app.whisper_setup.subprocess.Popen')
        self.popen = self.popen_patcher.start()
        self.addCleanup(self.popen_patcher.stop)
        self.process = self.popen.return_value.__enter__.return_value
        self.process.communicate.return_value = ('', None)
        self.process.returncode = 0
        self.process.poll.return_value = 0

    def test_only_installer_process_goes_online(self):
        with patch.dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'):
            run_whisper_installer(self.ctx)
            self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
            self.assertEqual(os.environ['TRANSFORMERS_OFFLINE'], '1')
        args, kwargs = self.popen.call_args
        self.assertEqual(args[0][-1], '--install-whisper')
        self.assertEqual(kwargs['env']['HF_HUB_OFFLINE'], '0')
        self.assertEqual(kwargs['env']['TRANSFORMERS_OFFLINE'], '0')
        self.ctx.progress.assert_called_once()

    def test_installer_error_is_surfaced(self):
        self.process.returncode = 1
        self.process.communicate.return_value = ('Модель не прошла проверку', None)
        with self.assertRaisesRegex(RuntimeError, 'Модель не прошла проверку'):
            run_whisper_installer(self.ctx)
        self.ctx.progress.assert_not_called()

    def test_cancelled_before_start_does_not_spawn_process(self):
        self.ctx.check.side_effect = InterruptedError('cancelled')
        with self.assertRaises(InterruptedError):
            run_whisper_installer(self.ctx)
        self.popen.assert_not_called()

    def test_cancelled_while_running_kills_and_reaps_process(self):
        self.ctx.check.side_effect = [None, None, InterruptedError('cancelled')]
        self.process.poll.return_value = None
        self.process.communicate.side_effect = [subprocess.TimeoutExpired('installer', 0.25), ('', None)]
        with self.assertRaises(InterruptedError):
            run_whisper_installer(self.ctx)
        self.process.kill.assert_called_once_with()
        self.assertEqual(self.process.communicate.call_count, 2)
        self.assertEqual(self.process.communicate.call_args.args, ())
        self.ctx.progress.assert_not_called()


if __name__ == '__main__':
    unittest.main()
