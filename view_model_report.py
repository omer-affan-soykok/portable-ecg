"""Open the latest completed model-development report without retraining."""
import json
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent / 'results/model_development'
    pointer = root / 'latest.json'
    if not pointer.exists():
        raise SystemExit('No completed model-development run. Run optimize_classifier.py first.')
    run = json.loads(pointer.read_text())['run']
    if Path(run).name != run:
        raise ValueError('Invalid report run identifier.')
    folder = root / run
    summary = json.loads((folder / 'summary.json').read_text())
    print(json.dumps(summary, indent=2))
    print('Offline reference-centered results; reserved test records remain untouched.')
    print('Report:', folder)
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.imshow(plt.imread(folder / 'selected_model_report.png'))
    axis.axis('off')
    figure.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
