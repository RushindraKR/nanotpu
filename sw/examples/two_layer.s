; two_layer.s - hand-written NanoTPU program (N = 8)
;   layer 1 : X[16 x 16] . W1[16 x 8] + b1 -> ReLU -> H   (2 K-tiles)
;   layer 2 : H[16 x 8]  . W2[8 x 8]       -> Y            (1 tile)
; memory map (rows):  UB  : X tiles at 0 / 16, H at 32, Y at 48
;                     WB  : W1 tiles at 0 / 8, W2 at 16
;                     ACC : layer 1 at 0 (bias pre-loaded by host), layer 2 at 16

        SETQ   20000                       ; requant multiplier for layer 1
        LOADW  wb=0                        ; W1 tile k=0 -> shadow
        MATMUL ub=0  acc=0 rows=16 SW ACC  ; acc += X[:,0:8]  . W1[0:8]
        LOADW  wb=8                        ; overlaps with the MATMUL above
        MATMUL ub=16 acc=0 rows=16 SW ACC  ; acc += X[:,8:16] . W1[8:16]
        ACT    acc=0 ub=32 rows=16 shift=22 RELU
        SETQ   18000
        LOADW  wb=16
        MATMUL ub=32 acc=16 rows=16 SW     ; overwrite (no bias)
        ACT    acc=16 ub=48 rows=16 shift=21
        HALT
