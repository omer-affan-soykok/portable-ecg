"""Launcher artifact checks and safe subprocess dispatch, without opening apps."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from project import WORKFLOWS, command, launch, menu, model_run, readiness


class LauncherTests(unittest.TestCase):
    def test_argv_preserves_spaces_and_flags(self):
        argv = command(Path('/project with spaces'), 'udp', ['--bind', '0.0.0.0', '--record'])
        self.assertEqual(argv[1], '/project with spaces/live_monitor.py')
        self.assertEqual(argv[2:], ['--source', 'udp', '--bind', '0.0.0.0', '--record'])

    def test_missing_data_does_not_block_simulation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for workflow in WORKFLOWS.values():
                (root/workflow.script).touch()
            state = readiness(root)
            self.assertTrue(state['simulate']['ready'])
            self.assertFalse(state['recorded']['ready'])
            self.assertFalse(state['model']['ready'])
            with patch('project.subprocess.run') as run:
                self.assertEqual(launch(root, 'recorded'), 2)
                run.assert_not_called()

    def test_dry_run_does_not_start_process(self):
        with patch('project.subprocess.run') as run:
            self.assertEqual(launch(Path('/missing'), 'simulate', dry_run=True), 0)
            run.assert_not_called()

    def test_subprocess_uses_current_python_no_shell(self):
        root = Path(__file__).resolve().parent
        with patch('project.subprocess.run') as run:
            run.return_value.returncode = 0
            self.assertEqual(launch(root, 'simulate'), 0)
            self.assertEqual(run.call_args.kwargs, {'cwd': root, 'check': False})

    def test_model_pointer_cannot_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pointer = root/'results/model_development/latest.json'
            pointer.parent.mkdir(parents=True)
            for bad in ['../elsewhere', '..', '.', 2]:
                pointer.write_text(json.dumps({'run': bad}))
                self.assertIsNone(model_run(root))

    def test_menu_handles_invalid_selection_and_exit(self):
        with patch('builtins.input', side_effect=['wrong', '0']), patch('project.launch') as run:
            self.assertEqual(menu(Path('/missing')), 0)
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
