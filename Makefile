.PHONY: train verify figures analyze

train:
	python scripts/train.py --config configs/cifar10_quick.json

verify:
	python scripts/verify_artifacts.py --run-dir outputs/cifar10_quick

figures:
	python scripts/make_figures.py --run-dir outputs/cifar10_quick

analyze:
	python scripts/analyze_gates.py --run-dir outputs/cifar10_quick

sweep:
	python scripts/run_sweep.py --config configs/cifar10_quick.json --name lambda_sweep

gate-sweep:
	python scripts/run_sweep.py --config configs/cifar10_quick.json --name gate_sweep --gate-types unstructured structured hard_concrete

update-readme:
	python scripts/update_readme_results.py --results outputs/lambda_sweep/sweep_summary.json

sweep-figures:
	python scripts/make_sweep_figures.py --summary outputs/strong_lambda_sweep/sweep_summary.json
