"""Check, evaluate, plot, import or reproduce optimization of the final rover."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = 'solution'

import numpy as np
import torch

from .controller import ROOT, validate_candidate
from .evaluation import Budget, BudgetExpired, evaluate, fingerprint, save_json


def print_check_summary(proof):
    """Display the saved benchmark result and verification status concisely."""
    result = proof['stored_result']
    print('ESA Morphing Rovers - Saved result verification')
    print(f"Mean fitness: {result['mean_fitness']:.6f}")
    print(f"Samples collected: {result['collected']}/{result['total_scenarios']}")
    print(f"Evaluation environment: {result.get('evaluation_environment', 'recorded runtime')}")
    print('Chromosome, file identity and score consistency: PASS')
    print('Independent saved evaluations: MATCH (30 scenarios)')
    missing = ', '.join(f"Map {case['map']} / Scenario {case['scenario']}"
                        for case in result['missing_cases'])
    print('Unsuccessful missions: ' + (missing or 'none'))
    print('Check mode: saved evidence; no new missions simulated.')


def show_saved_plots():
    """Display the saved journeys and masks in interactive Matplotlib windows."""
    from .report import plot_artifacts
    plot_artifacts(show=True)


def main():
    import sys

    if len(sys.argv) > 1 and sys.argv[1] in ('campaign', 'import'):
        import importlib

        module_name = 'import_results' if sys.argv[1] == 'import' else 'campaign'
        entry = importlib.import_module('solution.' + module_name)
        sys.argv = [str(Path(entry.__file__)), *sys.argv[2:]]
        entry.main()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'command',
        nargs='?',
        default='demo',
        choices=['demo', 'check', 'evaluate', 'plot', 'campaign', 'import'],
    )
    parser.add_argument(
        '--candidate',
        type=Path,
        default=Path(__file__).resolve().parent / 'artifacts/best_candidate.npy',
    )
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/evaluate_saved')
    parser.add_argument('--seconds', type=float, default=180)
    parser.add_argument('--json', action='store_true', help='Print the complete machine-readable verification record.')
    args, remaining = parser.parse_known_args()
    torch.set_num_threads(1)
    if remaining:
        parser.error('Unknown arguments: ' + ' '.join(remaining))
    candidate = validate_candidate(np.load(args.candidate, allow_pickle=False))
    if args.command == 'demo' and args.candidate.resolve() != Path(__file__).resolve().parent / 'artifacts/best_candidate.npy':
        parser.error('The demo shows the saved final rover. Use check or evaluate for a different candidate.')
    if args.command in ('demo', 'check'):
        if args.candidate.resolve() == Path(__file__).resolve().parent / 'artifacts/best_candidate.npy':
            from .report import verify_artifacts

            proof = verify_artifacts()
            if args.json:
                print(json.dumps(proof, indent=2))
            else:
                print_check_summary(proof)
                if args.command == 'demo':
                    show_saved_plots()
            return
        print(json.dumps(
            {
                'candidate_fingerprint': fingerprint(candidate),
                'native_format_valid': True,
                'stored_result': json.loads(args.candidate.with_suffix('.json').read_text()),
            },
            indent=2,
        ))
        return
    if args.command == 'plot':
        show_saved_plots()
        return
    try:
        result = evaluate(
            candidate,
            args.output,
            [(m, s) for m in range(6) for s in range(5)],
            Budget(args.seconds),
        )
        print(json.dumps(result, indent=2))
    except BudgetExpired as error:
        args.output.mkdir(parents=True, exist_ok=True)
        save_json(args.output / 'budget_stop.json', {'message': str(error), 'resumable': True})
        print(str(error))


if __name__ == '__main__':
    main()
