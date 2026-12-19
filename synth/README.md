# Synthesis (Yosys + ABC → SKY130 HD)

`./run_all.sh` synthesises each block and writes `results.txt`
(columns: block, N, area µm², cells, ABC combinational delay ps).
SRAMs are black-boxed (`sram_blackbox.v`) because they would be SRAM macros.

The Liberty file is not committed because it is 12 MB. Download it with:

```bash
mkdir -p lib && curl -L -o lib/sky130_fd_sc_hd__tt_025C_1v80.lib \
  https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
```

| Block | N | Area (µm²) | Comb. delay (ns) |
|---|---|---:|---:|
| PE | – | 5,266 | 5.58 |
| Activation unit | 8 | 189,078 | 7.30 |
| Controller | 8 | 23,540 | 3.14 |
| Systolic array | 4 | 78,428 | 6.03 |
| Systolic array | 8 | 337,532 | 6.10 |
| Systolic array | 16 | 1,393,441 | 6.07 |
| Top (no SRAM) | 4 | 216,380 | 7.02 |
| Top (no SRAM) | 8 | 581,378 | 7.66 |
