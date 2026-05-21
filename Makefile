.PHONY: train finetune serve eval test help

help:
	@echo "Usage:"
	@echo "  make train     - Start pre-training"
	@echo "  make finetune  - Start SFT alignment"
	@echo "  make serve     - Start FastAPI server"
	@echo "  make eval      - Run benchmarks"
	@echo "  make test      - Run model architecture tests"

train:
	export PYTHONPATH=$$PYTHONPATH:. && python3 pretrain/train.py

finetune:
	export PYTHONPATH=$$PYTHONPATH:. && python3 alignment/sft/sft_train.py

serve:
	export PYTHONPATH=$$PYTHONPATH:. && python3 server/main.py

eval:
	export PYTHONPATH=$$PYTHONPATH:. && python3 -c "from evals.benchmarks import run_benchmarks; run_benchmarks(None)"

test:
	export PYTHONPATH=$$PYTHONPATH:. && python3 model/test_model.py
