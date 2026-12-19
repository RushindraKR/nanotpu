# NanoTPU - top-level make targets
PY ?= python3

.PHONY: all lint unit regress perf demo figures synth report clean

all: lint unit regress perf demo figures

lint:            ## Verilator -Wall lint for N = 4, 8, 16
	scripts/lint.sh

unit:            ## systolic-array unit testbench (N = 4, 8, 16)
	scripts/run_unit.sh

regress:         ## full system regression (directed + random) for N = 4, 8, 16
	$(PY) scripts/run_regression.py --seeds 16

perf:            ## utilisation / scaling sweeps on the RTL
	$(PY) scripts/perf_sweep.py

demo:            ## MNIST-style digits classifier running on the RTL
	$(PY) scripts/digits_demo.py

wave:            ## dump a VCD for the tiled GEMM test
	scripts/compile_sim.sh 8 && cd sim && vvp -n build/tb_N8_U10_A10_W10_I9.vvp \
	  +TESTDIR=tests/N8/t02_tiled_gemm_bias_relu +VCD

figures: wave     ## all plots and diagrams used by docs/report
	$(PY) scripts/make_figures.py
	cd docs/diagrams && for f in architecture pe; do dot -Tpng -Gdpi=180 $$f.dot -o ../figures/fig_$$f.png; dot -Tpdf $$f.dot -o ../figures/fig_$$f.pdf; done

synth:           ## Yosys + ABC on SKY130 HD (area / delay per block)
	synth/run_all.sh

report:          ## build report/NanoTPU_Technical_Report.pdf
	cd report && pdflatex -interaction=nonstopmode NanoTPU_Technical_Report.tex >/dev/null && \
	  pdflatex -interaction=nonstopmode NanoTPU_Technical_Report.tex >/dev/null

clean:
	rm -rf sim/build sim/tests sim/perf sim/demo
