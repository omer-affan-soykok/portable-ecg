"""Single entry point for the portable ECG project's existing workflows."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys


@dataclass(frozen=True)
class Workflow:
    title: str
    script: str
    defaults: tuple = ()
    requirement: str = ''
    description: str = ''


WORKFLOWS = {
    'simulate': Workflow('Synthetic live display', 'live_monitor.py',
                         description='250 Hz illustrative signal; no hardware or dataset required.'),
    'recorded': Workflow('Recorded ECG live display', 'recorded_monitor.py', requirement='record',
                         description='Local record 100 replayed at 250 Hz; no live classifier.'),
    'udp': Workflow('UDP device monitor', 'live_monitor.py', ('--source', 'udp'),
                    description='Listens on localhost by default. Use --bind 0.0.0.0 for a trusted LAN sender.'),
    'replay': Workflow('Replay newest saved session', 'replay_session.py', requirement='session',
                       description='Plays received packet samples using the saved sample clock.'),
    'review': Workflow('Review newest session integrity', 'review_live_session.py', requirement='session',
                       description='Checks packet/CSV consistency and delivery gaps; no diagnosis.'),
    'model': Workflow('View selected model report', 'view_model_report.py', requirement='model',
                      description='Displays saved results without training.'),
    'errors': Workflow('Inspect saved pipeline errors', 'inspect_pipeline_errors.py', requirement='audit',
                       description='Browse detected-beat evaluation errors without changing the model.'),
    'segment': Workflow('Inspect a local ECG segment', 'inspect_segment.py', requirement='record',
                        description='Inspect local record 100 with offline detector comparisons.'),
}


def model_run(project):
    pointer = project / 'results/model_development/latest.json'
    try:
        identifier = json.loads(pointer.read_text())['run']
        if not isinstance(identifier, str) or Path(identifier).name != identifier or identifier in {'.', '..'}:
            return None
        return pointer.parent / identifier
    except (OSError, ValueError, KeyError, TypeError):
        return None


def readiness(project):
    """Check local artifacts only; never read raw ECG, models or reserved records."""
    run = model_run(project)
    session = any((project / 'results/live_sessions').glob('*/packets.jsonl'))
    record = all((project / f'data/raw/mitdb/100.{suffix}').is_file() for suffix in ['hea', 'dat', 'atr'])
    model = run is not None and all((run / name).is_file() for name in ['summary.json', 'selected_model_report.png'])
    audit = run is not None and any((run / 'detected_pipeline').glob('*/manifest.json'))
    availability = {'record': record, 'session': session, 'model': model, 'audit': audit}
    hints = {
        'record': 'Missing local record 100. See MULTI_RECORD_STUDY.md for data preparation.',
        'session': 'No saved session. Start simulation and click Start recording first.',
        'model': 'No completed selected-model report. See MODEL_DEVELOPMENT.md.',
        'audit': 'No saved detected-pipeline audit. Run evaluate_selected_pipeline.py after model development.',
    }
    return {name: {'title': workflow.title,
                   'ready': (project / workflow.script).is_file() and availability.get(workflow.requirement, True),
                   'message': ('Script is missing.' if not (project / workflow.script).is_file() else
                               hints[workflow.requirement] if workflow.requirement and not availability[workflow.requirement]
                               else workflow.description)}
            for name, workflow in WORKFLOWS.items()}


def command(project, name, extra=()):
    if name not in WORKFLOWS:
        raise ValueError('Unknown workflow.')
    workflow = WORKFLOWS[name]
    # argv list, not a shell command: paths/spaces and user flags remain literal.
    return [sys.executable, str(project / workflow.script), *workflow.defaults, *extra]


def launch(project, name, extra=(), dry_run=False):
    argv = command(project, name, extra)
    if dry_run:
        print(json.dumps(argv))
        return 0
    # Explicit flags may select a different existing record/session. Let the
    # underlying script validate those instead of blocking on default readiness.
    state = readiness(project)[name]
    if not state['ready'] and not extra:
        print(state['message'])
        return 2
    print(WORKFLOWS[name].description, flush=True)
    try:
        return subprocess.run(argv, cwd=project, check=False).returncode
    except KeyboardInterrupt:
        print('\nWorkflow interrupted. Returning to launcher.')
        return 130
    except OSError as error:
        print(f'Could not start workflow: {error}')
        return 2


def menu(project):
    keys = list(WORKFLOWS)
    while True:
        print('\nPortable ECG — software launcher\nEducational prototype; no live diagnosis.')
        status = readiness(project)
        for index, name in enumerate(keys, 1):
            label = 'available' if status[name]['ready'] else 'needs setup'
            print(f'{index}. {WORKFLOWS[name].title} [{label}]')
        print('0. Exit\nClose graph windows to return to this menu. Ctrl+C interrupts a workflow.')
        try:
            choice = input('Choose a number: ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\nLauncher closed.')
            return 0
        if choice == '0':
            return 0
        if not choice.isdecimal() or not 1 <= int(choice) <= len(keys):
            print('Enter one of the listed numbers.')
            continue
        launch(project, keys[int(choice) - 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='Example: project.py udp --bind 0.0.0.0 --reconnect-after 3 --record')
    parser.add_argument('workflow', nargs='?', choices=['menu', 'status', *WORKFLOWS], default='menu')
    parser.add_argument('--dry-run', action='store_true', help='Print the child argv without launching.')
    args, extra = parser.parse_known_args()
    project = Path(__file__).resolve().parent
    if args.workflow == 'status':
        if extra:
            parser.error('status does not accept workflow options.')
        print(json.dumps(readiness(project), indent=2))
        return 0
    if args.workflow == 'menu':
        if extra or args.dry_run:
            parser.error('Choose a workflow to pass options or use --dry-run.')
        if not sys.stdin.isatty():
            print(json.dumps(readiness(project), indent=2))
            print('Use an interactive terminal for the menu, or specify a workflow.')
            return 0
        return menu(project)
    return launch(project, args.workflow, extra, args.dry_run)


if __name__ == '__main__':
    raise SystemExit(main())
