# One launcher for everyday project use

Open `project.py` in VS Code and choose **Run Python → Run Python File in
Terminal**. Select the project's `.venv` interpreter first. The terminal shows
numbered choices for synthetic monitoring, recorded ECG monitoring, UDP,
recording replay/review, saved model reports, pipeline errors and ECG segments.
Enter a number and press Enter. Close graph windows to return to the menu.
Enter 0 to exit. A workflow error returns to the launcher without changing the
other workflows or automatically downloading/training anything.

The menu marks workflows as available or needing setup based on local scripts
and artifacts. These checks do not load model files or raw ECG, inspect reserved
test data, test network access or establish model correctness. Individual scripts
still validate their own inputs. Missing data produces guidance rather than
launching training or downloads. Each workflow runs in a separate process with
the same interpreter and the project folder as its working directory.

## Terminal shortcuts

From the project folder with the virtual environment active:

```sh
python project.py status
python project.py simulate
python project.py recorded --record 105 --start 600 --duration 30
python project.py udp --bind 0.0.0.0 --reconnect-after 3 --record
python project.py review
python project.py replay --speed 2
python project.py model
python project.py errors
python project.py segment
```

The UDP menu choice uses localhost and manual reconnect by default. The command
above opens network interfaces and opts into timed reconnect; see
DEVICE_PROTOCOL.md before using it on a trusted LAN.

Extra workflow arguments are forwarded as literal argument values without a
shell. To preview the interpreter, script and arguments without launching:

```sh
python project.py udp --dry-run --bind 0.0.0.0 --reconnect-after 3
```

To see script-specific help, run that script directly, such as
`python live_monitor.py --help`. A noninteractive invocation of `project.py`
without a workflow prints status and exits rather than waiting for input.
Saved-model and error viewers use existing results and do not train. Long-running
training and dataset preparation remain explicit separate scripts documented in
README.md; they are intentionally absent from the everyday menu.

The launcher does not connect ML classification to live monitoring. Hardware
acquisition and calibration remain pending, and the classifier remains weak on
S beats. The launcher is a convenience layer, not a change to those boundaries.
