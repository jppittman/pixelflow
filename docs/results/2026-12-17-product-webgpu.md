# WebGPU prices for finite demands

I measured the [ordered field](../../pixelflow-runtime/examples/product_export.rs)
in headless Chrome on an Apple Metal 3 adapter. I used one device per run
and a local HTTP server. I compared direct evaluation with the same field
at four dispatch prices using `price_compute`. Each cell gives the median
of eleven sequential pulls in milliseconds, including queue submission,
input upload, final readback and a fresh result array. The measurements
exclude network setup, pipeline creation and host compilation. Every pull
was checked point by point against an independent running total of the
integer input `i % 19 - 9` after timing.

| Points | Direct | 1 million | 5 million | 20 million | 70 million |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2.695 | 0.660 | 0.670 | 0.380 | 0.400 |
| 44,100 | 14.080 | 0.750 | 0.765 | 0.910 | 0.885 |
| 65,537 | 23.500 | 0.825 | 0.695 | 1.035 | 1.155 |
| 262,144 | 314.745 | 1.300 | 1.345 | 1.390 | 1.880 |

The [device prices](../../pixelflow-core/src/lattice/quotient/web.rs)
charge five million relative units per launch. At these widths the chosen
radices were 64×128, 21×30×70, 32×32×128 and 8×16×32×64. The third shape
uses identity extension. Pipeline preparation for these four runs took
17.5, 27.6, 18.6 and 14.3 ms. That cost is paid once per prepared program.

These are initial prices for repeated use on one device. The measurements
vary even when two prices select the same product. Short fields can stay
direct. Another adapter can supply its own prices without changing the
legal shapes or the shaders for any given shape. The [browser example](../../pixelflow-runtime/web/README.md)
also exercises nonaligned lengths, concurrent pulls and error reporting.
